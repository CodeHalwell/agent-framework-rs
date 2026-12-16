//! JSON-RPC 2.0 over newline-delimited JSON, both directions at once.
//!
//! The reader handles each incoming message before reading the next:
//! notifications are dispatched synchronously, so every `session/update`
//! that precedes a response has been routed by the time that response
//! resolves. Incoming requests are dispatched synchronously too (so a
//! handler can record what it needs in order) and then answered from a task
//! of their own, so a slow host decision never stalls the stream.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use agent_framework_sandbox::{BoxedRead, BoxedWrite};
use futures::future::BoxFuture;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{oneshot, watch, Mutex, MutexGuard, Notify};

use crate::error::{AcpError, RpcError};
use crate::schema::error_codes;

/// How much of the agent's standard error is kept for error messages.
const STDERR_TAIL: usize = 4096;

/// What the connection hands incoming traffic to.
pub(crate) trait Dispatcher: Send + Sync + 'static {
    /// A notification. Called on the reader, in arrival order.
    fn notification(&self, method: &str, params: Value);

    /// A request. Called on the reader, in arrival order, so bookkeeping
    /// done before returning sees messages in order; the returned future
    /// runs on its own task.
    fn request(&self, method: &str, params: Value) -> BoxFuture<'static, Result<Value, RpcError>>;
}

type Pending = Arc<StdMutex<HashMap<u64, oneshot::Sender<Response>>>>;

/// A response, and when it arrived.
pub(crate) struct Response {
    pub at: tokio::time::Instant,
    pub result: Result<Value, RpcError>,
}
type Writer = Arc<Input>;
/// Incoming requests still being answered, by their id as JSON text.
type Inflight = Arc<StdMutex<HashMap<String, tokio::task::AbortHandle>>>;

pub(crate) struct RpcConnection {
    writer: Writer,
    pending: Pending,
    inflight: Inflight,
    next_id: AtomicU64,
    closed: Arc<AtomicBool>,
    closed_notify: Arc<Notify>,
    stderr: Arc<StdMutex<String>>,
}

/// The agent's input: one writer at a time, each message a whole line.
pub(crate) struct Input {
    stream: Mutex<Option<BoxedWrite>>,
    /// Set when the input is being closed, to interrupt a write the agent
    /// has stopped reading.
    closing: watch::Sender<bool>,
}

impl Input {
    fn new(stream: BoxedWrite) -> Self {
        Self {
            stream: Mutex::new(Some(stream)),
            closing: watch::Sender::new(false),
        }
    }
}

/// Holds the input while one line is written. If the write does not finish
/// (it failed, or its future was dropped part-way, by a timeout or by
/// [`RpcConnection::close_input`]), part of the line may already be in the
/// pipe and anything written after it would be read as garbage, so the
/// input is closed instead.
struct LineInFlight<'a> {
    slot: MutexGuard<'a, Option<BoxedWrite>>,
    finished: bool,
}

impl Drop for LineInFlight<'_> {
    fn drop(&mut self) {
        if !self.finished && self.slot.take().is_some() {
            tracing::debug!(
                target: "agent_framework::acp",
                "a message to the agent was cut off; its input is closed"
            );
        }
    }
}

async fn write_message(input: &Input, message: &Value) -> Result<(), AcpError> {
    let mut line = message.to_string();
    line.push('\n');
    let mut closing = input.closing.subscribe();
    if *closing.borrow_and_update() {
        return Err(AcpError::ShutDown);
    }
    let write = async {
        let slot = input.stream.lock().await;
        if slot.is_none() {
            return Err(AcpError::ShutDown);
        }
        let mut in_flight = LineInFlight {
            slot,
            finished: false,
        };
        let stream = in_flight.slot.as_mut().expect("checked above");
        let result = async {
            stream.write_all(line.as_bytes()).await?;
            stream.flush().await
        }
        .await;
        in_flight.finished = result.is_ok();
        result.map_err(|_| AcpError::ConnectionClosed {
            stderr: String::new(),
        })
    };
    tokio::select! {
        result = write => result,
        _ = closing.wait_for(|closing| *closing) => Err(AcpError::ShutDown),
    }
}

fn lock<T>(mutex: &StdMutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

impl RpcConnection {
    /// Start reading `stdout` (and `stderr`, for diagnostics) and writing
    /// to `stdin`.
    pub fn start(
        stdin: BoxedWrite,
        stdout: BoxedRead,
        stderr: Option<BoxedRead>,
        dispatcher: Arc<dyn Dispatcher>,
    ) -> Arc<Self> {
        let connection = Arc::new(Self {
            writer: Arc::new(Input::new(stdin)),
            pending: Arc::new(StdMutex::new(HashMap::new())),
            inflight: Arc::new(StdMutex::new(HashMap::new())),
            next_id: AtomicU64::new(0),
            closed: Arc::new(AtomicBool::new(false)),
            closed_notify: Arc::new(Notify::new()),
            stderr: Arc::new(StdMutex::new(String::new())),
        });
        if let Some(mut pipe) = stderr {
            let tail = connection.stderr.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 1024];
                while let Ok(n) = pipe.read(&mut buf).await {
                    if n == 0 {
                        break;
                    }
                    let chunk = String::from_utf8_lossy(&buf[..n]);
                    tracing::debug!(target: "agent_framework::acp", stderr = %chunk);
                    let mut t = lock(&tail);
                    t.push_str(&chunk);
                    if t.len() > STDERR_TAIL {
                        let mut cut = t.len() - STDERR_TAIL;
                        while !t.is_char_boundary(cut) {
                            cut += 1;
                        }
                        t.drain(..cut);
                    }
                }
            });
        }
        let reader = ReaderState {
            writer: connection.writer.clone(),
            pending: connection.pending.clone(),
            inflight: connection.inflight.clone(),
            closed: connection.closed.clone(),
            closed_notify: connection.closed_notify.clone(),
            dispatcher,
        };
        tokio::spawn(reader.run(stdout));
        connection
    }

    /// The tail of the agent's standard error.
    pub fn stderr_tail(&self) -> String {
        lock(&self.stderr).trim().to_string()
    }

    fn closed_error(&self) -> AcpError {
        AcpError::ConnectionClosed {
            stderr: self.stderr_tail(),
        }
    }

    /// Whether the agent's output has ended.
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }

    /// Send a request and wait for its response, for at most `timeout`,
    /// sending included.
    pub async fn request(
        &self,
        method: &str,
        params: Value,
        timeout: Option<Duration>,
    ) -> Result<Value, AcpError> {
        let deadline = timeout.map(|limit| tokio::time::Instant::now() + limit);
        let mut response = match deadline {
            Some(deadline) => {
                match tokio::time::timeout_at(deadline, self.send_request(method, params)).await {
                    Ok(sent) => sent?,
                    Err(_) => return Err(AcpError::Timeout(method.to_string())),
                }
            }
            None => self.send_request(method, params).await?,
        };
        self.response(method, &mut response, deadline).await
    }

    /// Wait for the answer to a request sent with
    /// [`send_request`](Self::send_request), until `deadline`. Dropping
    /// the future leaves `response` with the caller, still waiting; once
    /// the caller drops `response` too, an answer is no longer waited for.
    pub async fn response(
        &self,
        method: &str,
        response: &mut PendingResponse,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<Value, AcpError> {
        let outcome = match deadline {
            Some(deadline) => match tokio::time::timeout_at(deadline, &mut response.rx).await {
                Ok(outcome) => outcome,
                Err(_) => {
                    lock(&self.pending).remove(&response.id);
                    return Err(AcpError::Timeout(method.to_string()));
                }
            },
            None => (&mut response.rx).await,
        };
        match outcome {
            Ok(Response {
                result: Ok(value), ..
            }) => Ok(value),
            Ok(Response {
                result: Err(error), ..
            }) => Err(AcpError::rpc(method, error)),
            Err(_) => Err(self.closed_error()),
        }
    }

    /// Send a request now; its response arrives on the returned receiver.
    /// Dropping the future before it finishes withdraws the request (and,
    /// if the message was part-written, closes the agent's input).
    pub async fn send_request(
        &self,
        method: &str,
        params: Value,
    ) -> Result<PendingResponse, AcpError> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        lock(&self.pending).insert(id, tx);
        let withdraw = Withdraw {
            pending: &self.pending,
            id,
            armed: true,
        };
        // The reader marks the connection closed before failing what is
        // pending, so either it sees this entry or this sees the mark.
        if self.is_closed() {
            return Err(self.closed_error());
        }
        let message = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        if let Err(error) = write_message(&self.writer, &message).await {
            return Err(match error {
                AcpError::ConnectionClosed { .. } => self.closed_error(),
                other => other,
            });
        }
        withdraw.disarm();
        Ok(PendingResponse {
            id,
            rx,
            pending: self.pending.clone(),
        })
    }

    /// Send a notification.
    pub async fn notify(&self, method: &str, params: Value) -> Result<(), AcpError> {
        let message = json!({"jsonrpc": "2.0", "method": method, "params": params});
        write_message(&self.writer, &message).await
    }

    /// Close the agent's input. Further writes fail with
    /// [`AcpError::ShutDown`], and a write the agent has stopped reading is
    /// interrupted rather than waited for.
    pub async fn close_input(&self) {
        self.writer.closing.send_replace(true);
        if let Some(mut stream) = self.writer.stream.lock().await.take() {
            let _ = stream.shutdown().await;
        }
    }

    /// Wait for the agent's output to end, for at most `limit`. Returns
    /// whether it did.
    pub async fn wait_closed(&self, limit: Duration) -> bool {
        let wait = async {
            loop {
                let notified = self.closed_notify.notified();
                if self.is_closed() {
                    return;
                }
                notified.await;
            }
        };
        tokio::time::timeout(limit, wait).await.is_ok()
    }
}

/// Removes a request from the pending table unless it was sent.
struct Withdraw<'a> {
    pending: &'a Pending,
    id: u64,
    armed: bool,
}

impl Withdraw<'_> {
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for Withdraw<'_> {
    fn drop(&mut self) {
        if self.armed {
            lock(self.pending).remove(&self.id);
        }
    }
}

/// The answer to a sent request, still to come. Dropped, it stops waiting:
/// the entry goes from the pending table, and an answer arriving later is
/// ignored rather than kept until the connection ends.
pub(crate) struct PendingResponse {
    id: u64,
    pub rx: oneshot::Receiver<Response>,
    pending: Pending,
}

impl Drop for PendingResponse {
    fn drop(&mut self) {
        lock(&self.pending).remove(&self.id);
    }
}

struct ReaderState {
    writer: Writer,
    pending: Pending,
    inflight: Inflight,
    closed: Arc<AtomicBool>,
    closed_notify: Arc<Notify>,
    dispatcher: Arc<dyn Dispatcher>,
}

impl ReaderState {
    async fn run(self, stdout: BoxedRead) {
        let mut lines = BufReader::new(stdout).lines();
        loop {
            let line = match lines.next_line().await {
                Ok(Some(line)) => line,
                Ok(None) => break,
                Err(error) => {
                    tracing::debug!(target: "agent_framework::acp", %error, "agent output failed");
                    break;
                }
            };
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Ok(message) = serde_json::from_str::<Value>(line) else {
                tracing::debug!(target: "agent_framework::acp", "skipping non-JSON agent output");
                continue;
            };
            self.handle(message);
        }
        self.closed.store(true, Ordering::SeqCst);
        let waiting: Vec<_> = lock(&self.pending).drain().collect();
        drop(waiting);
        let running: Vec<_> = lock(&self.inflight).drain().map(|(_, h)| h).collect();
        for handle in running {
            handle.abort();
        }
        self.closed_notify.notify_waiters();
    }

    fn handle(&self, message: Value) {
        let id = message.get("id").filter(|id| !id.is_null()).cloned();
        match (message.get("method").and_then(Value::as_str), id) {
            (Some(method), Some(id)) => self.incoming_request(method, id, &message),
            (Some("$/cancel_request"), None) => {
                if let Some(id) = message.pointer("/params/requestId") {
                    self.cancel_incoming(id.clone());
                }
            }
            (Some(method), None) => {
                let params = message.get("params").cloned().unwrap_or(Value::Null);
                self.dispatcher.notification(method, params);
            }
            (None, Some(id)) => {
                let Some(id) = id.as_u64() else {
                    tracing::debug!(target: "agent_framework::acp", %id, "response to an unknown id");
                    return;
                };
                let Some(sender) = lock(&self.pending).remove(&id) else {
                    return;
                };
                let result = match message.get("error") {
                    Some(error) if !error.is_null() => Err(RpcError::from_wire(error)),
                    _ => Ok(message.get("result").cloned().unwrap_or(Value::Null)),
                };
                let _ = sender.send(Response {
                    at: tokio::time::Instant::now(),
                    result,
                });
            }
            (None, None) => {
                tracing::debug!(target: "agent_framework::acp", "skipping a message with neither method nor id");
            }
        }
    }

    fn incoming_request(&self, method: &str, id: Value, message: &Value) {
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        let answer = self.dispatcher.request(method, params);
        let key = id.to_string();
        let writer = self.writer.clone();
        let inflight = self.inflight.clone();
        let task_key = key.clone();
        // Registered under the lock before the task can finish and claim it.
        let mut running = lock(&self.inflight);
        let task = tokio::spawn(async move {
            let outcome = answer.await;
            // Whoever removes the entry answers: this task, or a
            // `$/cancel_request` that got there first.
            if lock(&inflight).remove(&task_key).is_none() {
                return;
            }
            let reply = match outcome {
                Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
                Err(error) => json!({"jsonrpc": "2.0", "id": id, "error": error.to_wire()}),
            };
            let _ = write_message(&writer, &reply).await;
        });
        running.insert(key, task.abort_handle());
    }

    fn cancel_incoming(&self, id: Value) {
        let Some(handle) = lock(&self.inflight).remove(&id.to_string()) else {
            return;
        };
        handle.abort();
        let writer = self.writer.clone();
        tokio::spawn(async move {
            let reply = json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": RpcError::new(error_codes::REQUEST_CANCELLED, "request cancelled").to_wire(),
            });
            let _ = write_message(&writer, &reply).await;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Ignore;

    impl Dispatcher for Ignore {
        fn notification(&self, _method: &str, _params: Value) {}

        fn request(
            &self,
            method: &str,
            _params: Value,
        ) -> BoxFuture<'static, Result<Value, RpcError>> {
            let error = RpcError::method_not_found(method);
            Box::pin(async move { Err(error) })
        }
    }

    #[tokio::test]
    async fn a_request_let_go_of_while_waiting_is_no_longer_waited_for() {
        // An agent that reads what it is sent and never answers.
        let (stdin, _agent_reads) = tokio::io::duplex(64 * 1024);
        let (_agent_writes, stdout) = tokio::io::duplex(64 * 1024);
        let rpc = RpcConnection::start(Box::pin(stdin), Box::pin(stdout), None, Arc::new(Ignore));
        let mut asked = Box::pin(rpc.request("session/set_model", json!({}), None));
        assert!(futures::poll!(&mut asked).is_pending());
        assert_eq!(lock(&rpc.pending).len(), 1, "sent, and waiting");
        drop(asked);
        assert!(lock(&rpc.pending).is_empty());
        // So is a response taken from `send_request` and then dropped.
        let pending = rpc
            .send_request("session/set_model", json!({}))
            .await
            .unwrap();
        assert_eq!(lock(&rpc.pending).len(), 1);
        drop(pending);
        assert!(lock(&rpc.pending).is_empty());
    }
}
