//! [`AcpClient`]: one agent process, initialized, hosting sessions.

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

use agent_framework_sandbox::{
    ExecutionBoundary, LaunchSpec, LocalProcessBoundary, OwnedProcess, ProcessIdentity,
    ShutdownPolicy, ShutdownReport,
};
use futures::future::{BoxFuture, FutureExt, Shared};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, Mutex, Notify};
use tokio::time::Instant;

use crate::error::{AcpError, Result, RpcError};
use crate::fs::FileSystemAccess;
use crate::permissions::{PermissionBroker, PermissionHandler, RejectAll};
use crate::rpc::{Dispatcher, PendingResponse, RpcConnection};
use crate::schema::{
    error_codes, object, AgentCapabilities, AuthMethod, ClientCapabilities, FileSystemCapability,
    Implementation, InitializeResponse, SessionSetup, SessionUpdate, PROTOCOL_VERSION,
};
use crate::session::{AcpSession, CloseOutcome, SessionConfig, SessionEvent, SessionShared};

/// How to start an agent: a program and its arguments and environment.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AgentCommand {
    /// The executable, found on `PATH` when it has no directory part.
    pub program: OsString,
    /// Its arguments.
    pub args: Vec<OsString>,
    /// Variables to set.
    pub env: Vec<(OsString, OsString)>,
    /// Inherited variables to remove (credentials, under a
    /// subscription-only policy).
    pub env_remove: Vec<OsString>,
    /// The process's working directory (sessions name their own).
    pub cwd: Option<PathBuf>,
}

impl AgentCommand {
    /// A command for `program`.
    pub fn new(program: impl Into<OsString>) -> Self {
        Self {
            program: program.into(),
            ..Default::default()
        }
    }

    /// Add an argument.
    pub fn arg(mut self, arg: impl Into<OsString>) -> Self {
        self.args.push(arg.into());
        self
    }

    /// Add arguments.
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    /// Set a variable.
    pub fn env(mut self, key: impl Into<OsString>, value: impl Into<OsString>) -> Self {
        self.env.push((key.into(), value.into()));
        self
    }

    /// Remove an inherited variable.
    pub fn env_remove(mut self, key: impl Into<OsString>) -> Self {
        self.env_remove.push(key.into());
        self
    }

    /// Set the process's working directory.
    pub fn cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// The launch spec for an [`ExecutionBoundary`].
    pub fn to_launch_spec(&self) -> LaunchSpec {
        LaunchSpec {
            program: self.program.clone(),
            args: self.args.clone(),
            cwd: self.cwd.clone(),
            env: self.env.clone(),
            env_remove: self.env_remove.clone(),
        }
    }
}

/// How long each stage may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timeouts {
    /// `initialize`.
    pub initialize: Duration,
    /// Session setup, selections, `authenticate` and `session/close`.
    pub request: Duration,
    /// A whole prompt turn. `None` waits as long as the agent works.
    pub prompt: Option<Duration>,
    /// After a turn times out and is cancelled, how long the agent gets to
    /// acknowledge before the turn fails. Also how long sending a
    /// cancellation may take.
    pub cancel_grace: Duration,
    /// After the agent's input is closed, how long its last events get to
    /// arrive.
    pub drain: Duration,
    /// How the agent process and its helpers are stopped.
    pub shutdown: ShutdownPolicy,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self {
            initialize: Duration::from_secs(60),
            request: Duration::from_secs(60),
            prompt: None,
            cancel_grace: Duration::from_secs(10),
            drain: Duration::from_secs(2),
            shutdown: ShutdownPolicy::default(),
        }
    }
}

/// What a client shutdown did.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct ClientShutdownReport {
    /// Each session still open, and how closing it went.
    pub sessions: Vec<(String, CloseOutcome)>,
    /// Whether the agent's output ended within the drain timeout.
    pub drained: bool,
    /// What stopping the process tree did.
    #[serde(skip)]
    pub process: ShutdownReport,
}

impl ClientShutdownReport {
    /// True when the boundary verified that no owned process was left
    /// running (see [`ShutdownReport::is_clean`]).
    pub fn is_clean(&self) -> bool {
        self.process.is_clean()
    }
}

/// Builds an [`AcpClient`].
pub struct AcpClientBuilder {
    command: AgentCommand,
    boundary: Arc<dyn ExecutionBoundary>,
    permissions: Arc<dyn PermissionHandler>,
    file_system: Option<Arc<dyn FileSystemAccess>>,
    client_info: Implementation,
    timeouts: Timeouts,
}

impl std::fmt::Debug for AcpClientBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpClientBuilder")
            .field("command", &self.command)
            .field("boundary", &self.boundary)
            .field("client_info", &self.client_info)
            .field("timeouts", &self.timeouts)
            .finish_non_exhaustive()
    }
}

impl AcpClientBuilder {
    /// Where the agent process runs (default: [`LocalProcessBoundary`]).
    pub fn boundary(mut self, boundary: Arc<dyn ExecutionBoundary>) -> Self {
        self.boundary = boundary;
        self
    }

    /// Who decides the agent's permission requests (default:
    /// [`RejectAll`]).
    pub fn permission_handler(mut self, handler: Arc<dyn PermissionHandler>) -> Self {
        self.permissions = handler;
        self
    }

    /// Serve the agent's file requests (default: none offered).
    pub fn file_system(mut self, file_system: Arc<dyn FileSystemAccess>) -> Self {
        self.file_system = Some(file_system);
        self
    }

    /// The client name and version sent in `initialize`.
    pub fn client_info(mut self, name: impl Into<String>, version: impl Into<String>) -> Self {
        self.client_info = Implementation {
            name: name.into(),
            title: None,
            version: version.into(),
        };
        self
    }

    /// Stage timeouts.
    pub fn timeouts(mut self, timeouts: Timeouts) -> Self {
        self.timeouts = timeouts;
        self
    }

    /// Start the agent and negotiate capabilities. On failure the process
    /// is shut down before the error is returned.
    pub async fn connect(self) -> Result<AcpClient> {
        let program = self.command.program.to_string_lossy().into_owned();
        let mut process = self
            .boundary
            .spawn(self.command.to_launch_spec())
            .await
            .map_err(|e| AcpError::Spawn {
                program: program.clone(),
                message: e.to_string(),
            })?;
        let (Some(stdin), Some(stdout)) = (process.take_stdin(), process.take_stdout()) else {
            process.shutdown(&ShutdownPolicy::immediate()).await;
            return Err(AcpError::Spawn {
                program,
                message: "the boundary returned no standard streams".into(),
            });
        };
        let routes = Arc::new(Routes::default());
        let broker = Arc::new(PermissionBroker::new(self.permissions));
        let capabilities = ClientCapabilities {
            fs: FileSystemCapability {
                read_text_file: self.file_system.as_ref().is_some_and(|f| f.can_read()),
                write_text_file: self.file_system.as_ref().is_some_and(|f| f.can_write()),
            },
            terminal: false,
        };
        let dispatcher = Arc::new(ClientDispatcher {
            routes: routes.clone(),
            broker: broker.clone(),
            file_system: self.file_system,
        });
        let rpc = RpcConnection::start(stdin, stdout, process.take_stderr(), dispatcher);
        let params = json!({
            "protocolVersion": PROTOCOL_VERSION,
            "clientCapabilities": capabilities,
            "clientInfo": self.client_info,
        });
        let negotiated = async {
            let value = rpc
                .request("initialize", params, Some(self.timeouts.initialize))
                .await?;
            if let Some(version) = value.get("protocolVersion").and_then(Value::as_u64) {
                if version != u64::from(PROTOCOL_VERSION) {
                    return Err(AcpError::UnsupportedProtocol {
                        agent: u16::try_from(version).unwrap_or(u16::MAX),
                        client: PROTOCOL_VERSION,
                    });
                }
            }
            serde_json::from_value::<InitializeResponse>(value)
                .map_err(|e| AcpError::Protocol(format!("invalid initialize response: {e}")))
        }
        .await;
        let init = match negotiated {
            Ok(init) => init,
            Err(error) => {
                rpc.close_input().await;
                rpc.wait_closed(self.timeouts.drain).await;
                let report = process.shutdown(&self.timeouts.shutdown).await;
                tracing::debug!(target: "agent_framework::acp", ?report, "stopped an agent that failed to initialize");
                let stderr = rpc.stderr_tail();
                return Err(match error {
                    // What the agent wrote before it went, to the end.
                    AcpError::ConnectionClosed { .. } if !stderr.is_empty() => {
                        AcpError::ConnectionClosed { stderr }
                    }
                    // A deadline stays a deadline: the agent may still have
                    // been starting.
                    other => {
                        if !stderr.is_empty() {
                            tracing::warn!(
                                target: "agent_framework::acp",
                                error = %other,
                                stderr = %stderr,
                                "the agent did not initialize"
                            );
                        }
                        other
                    }
                });
            }
        };
        tracing::debug!(
            target: "agent_framework::acp",
            agent = ?init.agent_info,
            "agent initialized"
        );
        Ok(AcpClient {
            inner: Arc::new(ClientInner {
                rpc,
                process: Mutex::new(Some(process)),
                init,
                routes,
                broker,
                timeouts: self.timeouts,
                shut_down: AtomicBool::new(false),
                stopping: StdMutex::new(None),
            }),
        })
    }
}

/// A connected, initialized agent process. Cheap to clone; every clone and
/// every session shares the one process.
///
/// Shut it down with [`AcpClient::shutdown`] to close sessions, drain the
/// agent's last events and stop its process tree in order. Dropping the
/// last handle without that still kills the whole tree.
#[derive(Clone)]
pub struct AcpClient {
    pub(crate) inner: Arc<ClientInner>,
}

impl std::fmt::Debug for AcpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpClient")
            .field("agent", &self.inner.init.agent_info)
            .finish_non_exhaustive()
    }
}

pub(crate) struct ClientInner {
    pub rpc: Arc<RpcConnection>,
    pub process: Mutex<Option<OwnedProcess>>,
    pub init: InitializeResponse,
    pub routes: Arc<Routes>,
    pub broker: Arc<PermissionBroker>,
    pub timeouts: Timeouts,
    pub shut_down: AtomicBool,
    /// The shutdown, once started: it runs as a task of its own, so a
    /// caller that stops waiting does not stop it.
    stopping: StdMutex<Option<Shared<BoxFuture<'static, ClientShutdownReport>>>>,
}

impl ClientInner {
    /// Turn an `auth_required` error into [`AcpError::AuthenticationRequired`].
    pub fn explain(&self, error: AcpError) -> AcpError {
        match error {
            AcpError::Rpc { error, .. } if error.code == error_codes::AUTH_REQUIRED => {
                AcpError::AuthenticationRequired {
                    message: error.message,
                    methods: self.init.auth_methods.clone(),
                }
            }
            other => other,
        }
    }

    pub fn ensure_open(&self) -> Result<()> {
        if self.shut_down.load(Ordering::SeqCst) {
            Err(AcpError::ShutDown)
        } else {
            Ok(())
        }
    }
}

impl AcpClient {
    /// Treat `calls` of `session_id` as finished: for a session resumed on
    /// this connection that finished them on an earlier one. A permission
    /// request for any of them is then refused without asking, as for a
    /// call finished on this connection; resuming does not replay history,
    /// so without this the agent's own word is all there is. Read them from
    /// the earlier session with [`AcpSession::finished_calls`].
    ///
    /// [`AcpSession::finished_calls`]: crate::AcpSession::finished_calls
    pub fn remember_finished_calls<I, S>(&self, session_id: &str, calls: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.inner
            .broker
            .remember_finished(session_id, calls.into_iter().map(Into::into));
    }

    /// Start building a client for `command`.
    pub fn builder(command: AgentCommand) -> AcpClientBuilder {
        AcpClientBuilder {
            command,
            boundary: Arc::new(LocalProcessBoundary::new()),
            permissions: Arc::new(RejectAll),
            file_system: None,
            client_info: Implementation {
                name: "agent-framework-rs".into(),
                title: None,
                version: env!("CARGO_PKG_VERSION").into(),
            },
            timeouts: Timeouts::default(),
        }
    }

    /// The agent's name and version.
    pub fn agent_info(&self) -> Option<&Implementation> {
        self.inner.init.agent_info.as_ref()
    }

    /// What the agent offers.
    pub fn capabilities(&self) -> &AgentCapabilities {
        &self.inner.init.agent_capabilities
    }

    /// The sign-in methods the agent offers.
    pub fn auth_methods(&self) -> &[AuthMethod] {
        &self.inner.init.auth_methods
    }

    /// The tail of the agent's standard error, for diagnostics.
    pub fn stderr_tail(&self) -> String {
        self.inner.rpc.stderr_tail()
    }

    /// Ask the agent to sign in with `method_id`. Agents sign in with the
    /// installed provider's own credentials; call this only when the host
    /// has chosen to (a `terminal` method is run by the host instead, not
    /// through this call).
    pub async fn authenticate(&self, method_id: &str) -> Result<()> {
        self.inner.ensure_open()?;
        self.inner
            .rpc
            .request(
                "authenticate",
                json!({"methodId": method_id}),
                Some(self.inner.timeouts.request),
            )
            .await?;
        Ok(())
    }

    /// Start a session, then apply `config`'s mode and exact model. If a
    /// selection fails the session is closed and the error returned.
    pub async fn new_session(&self, config: SessionConfig) -> Result<AcpSession> {
        self.inner.ensure_open()?;
        let params = setup_params(None, &config)?;
        // The agent may stream for the session before answering.
        let expecting = self.inner.routes.expect_new();
        let value = self
            .inner
            .rpc
            .request("session/new", params, Some(self.inner.timeouts.request))
            .await
            .map_err(|e| self.inner.explain(e))?;
        let setup: SessionSetup = serde_json::from_value(value)
            .map_err(|e| AcpError::Protocol(format!("invalid session/new response: {e}")))?;
        let id = setup
            .session_id
            .clone()
            .ok_or_else(|| AcpError::Protocol("session/new returned no sessionId".into()))?;
        let deadline = Instant::now() + self.inner.timeouts.request;
        let shared = self
            .inner
            .routes
            .register(&id, Setup::New, deadline)
            .await?;
        drop(expecting);
        let opening = Opening::new(&self.inner, shared);
        opening.shared.apply_setup(&setup);
        let session = AcpSession::new(opening.shared.clone(), self.clone());
        if let Err(error) = session.apply(&config).await {
            let _ = session.close().await;
            return Err(error);
        }
        opening.finish();
        Ok(session)
    }

    /// Load an earlier session (`session/load`). The agent replays its
    /// history first; those events are returned, each marked
    /// [`replayed`](SessionEvent::replayed), and their tool calls are
    /// recorded as finished so none can be approved or run again. A session
    /// already open on this client is refused with
    /// [`AcpError::SessionAlreadyOpen`], as by
    /// [`resume_session`](Self::resume_session).
    ///
    /// If the call is let go of before the agent answers, the session id
    /// stays held until the agent does (or the request times out), so the
    /// rest of its replay cannot reach a session loaded or resumed after
    /// it; such a call waits for that first.
    pub async fn load_session(
        &self,
        session_id: &str,
        config: SessionConfig,
    ) -> Result<(AcpSession, Vec<SessionEvent>)> {
        self.inner.ensure_open()?;
        if !self.capabilities().load_session {
            return Err(AcpError::CapabilityMissing("session/load"));
        }
        let params = setup_params(Some(session_id), &config)?;
        let deadline = Instant::now() + self.inner.timeouts.request;
        let mut opening = Opening::new(
            &self.inner,
            self.inner
                .routes
                .register(session_id, Setup::Load, deadline)
                .await?,
        );
        let shared = opening.shared.clone();
        let result = opening.request("session/load", params).await;
        shared.replaying.store(false, Ordering::SeqCst);
        let value = result?;
        if let Ok(setup) = serde_json::from_value::<SessionSetup>(value) {
            shared.apply_setup(&setup);
        }
        let mut replayed = Vec::new();
        {
            let mut events = shared.events.lock().await;
            while let Ok(event) = events.try_recv() {
                replayed.push(event);
            }
        }
        let session = AcpSession::new(shared, self.clone());
        if let Err(error) = session.apply(&config).await {
            let _ = session.close().await;
            return Err(error);
        }
        opening.finish();
        Ok((session, replayed))
    }

    /// Resume an earlier session without replaying it (`session/resume`).
    pub async fn resume_session(
        &self,
        session_id: &str,
        config: SessionConfig,
    ) -> Result<AcpSession> {
        self.inner.ensure_open()?;
        if !self.capabilities().supports_resume() {
            return Err(AcpError::CapabilityMissing("session/resume"));
        }
        let params = setup_params(Some(session_id), &config)?;
        let deadline = Instant::now() + self.inner.timeouts.request;
        let mut opening = Opening::new(
            &self.inner,
            self.inner
                .routes
                .register(session_id, Setup::Resume, deadline)
                .await?,
        );
        let value = opening.request("session/resume", params).await?;
        if let Ok(setup) = serde_json::from_value::<SessionSetup>(value) {
            opening.shared.apply_setup(&setup);
        }
        let session = AcpSession::new(opening.shared.clone(), self.clone());
        if let Err(error) = session.apply(&config).await {
            let _ = session.close().await;
            return Err(error);
        }
        opening.finish();
        Ok(session)
    }

    /// The processes the agent currently owns: itself and its helpers.
    pub async fn owned_processes(&self) -> Vec<ProcessIdentity> {
        match self.inner.process.lock().await.as_ref() {
            Some(process) => process.owned(),
            None => Vec::new(),
        }
    }

    /// Stop the agent in order: close every open session where the agent
    /// supports it (together, so an agent that has stopped answering costs
    /// one [`Timeouts::request`], not one per session), answer pending
    /// permission requests `cancelled`, close
    /// the agent's input, let its last events drain, then stop its process
    /// tree (the root gets [`ShutdownPolicy::exit_grace`] to exit by itself
    /// and run its hooks; anything left, including helpers that outlived an
    /// acknowledged close, is signalled and then killed).
    ///
    /// The shutdown runs to the end even if the caller stops waiting for
    /// it. Later and concurrent calls wait for the same shutdown and return
    /// its report.
    pub async fn shutdown(&self) -> ClientShutdownReport {
        let stopping = lock(&self.inner.stopping)
            .get_or_insert_with(|| {
                self.inner.shut_down.store(true, Ordering::SeqCst);
                let task = tokio::spawn(stop(self.inner.clone()));
                async move { task.await.unwrap_or_default() }
                    .boxed()
                    .shared()
            })
            .clone();
        stopping.await
    }
}

/// The body of [`AcpClient::shutdown`].
async fn stop(inner: Arc<ClientInner>) -> ClientShutdownReport {
    let inner = &*inner;
    let mut report = ClientShutdownReport::default();
    let sessions = inner.routes.open_sessions();
    let outcomes = futures::future::join_all(
        sessions
            .iter()
            .map(|shared| crate::session::close_shared(inner, shared)),
    )
    .await;
    for (shared, outcome) in sessions.iter().zip(outcomes) {
        report.sessions.push((shared.id.clone(), outcome));
    }
    inner.broker.cancel_all();
    inner.rpc.close_input().await;
    report.drained = inner.rpc.wait_closed(inner.timeouts.drain).await;
    if let Some(mut process) = inner.process.lock().await.take() {
        // Remember the tree while its ancestry is still visible.
        let _ = process.owned();
        report.process = process.shutdown(&inner.timeouts.shutdown).await;
    }
    tracing::debug!(
        target: "agent_framework::acp",
        clean = report.is_clean(),
        signalled = report.process.signalled.len(),
        "agent shut down"
    );
    report
}

/// A session registered while it is being opened. Unless
/// [`finish`](Self::finish)ed, dropping it (the setup failed, or the caller
/// let go of the call) takes the registration away again, so the id can be
/// loaded or resumed later. The agent may still have the session open; it
/// goes when the agent is shut down.
///
/// If the caller lets go while the agent has yet to answer `session/load`
/// or `session/resume`, the registration stays, closed, until the answer
/// comes or the request's deadline passes: until then the agent may still
/// be replaying, and those updates belong to no later session.
struct Opening<'a> {
    inner: &'a ClientInner,
    shared: Arc<SessionShared>,
    /// The request sent and not yet answered, with its deadline.
    asked: Option<(PendingResponse, Instant)>,
    finished: bool,
}

impl<'a> Opening<'a> {
    fn new(inner: &'a ClientInner, shared: Arc<SessionShared>) -> Self {
        Self {
            inner,
            shared,
            asked: None,
            finished: false,
        }
    }

    /// Ask the agent to open the session, within the request timeout.
    async fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        let inner = self.inner;
        let deadline = Instant::now() + inner.timeouts.request;
        let sent = tokio::time::timeout_at(deadline, inner.rpc.send_request(method, params))
            .await
            .unwrap_or_else(|_| Err(AcpError::Timeout(method.to_string())))
            .map_err(|error| inner.explain(error))?;
        let (pending, _) = self.asked.insert((sent, deadline));
        let answer = inner.rpc.response(method, pending, Some(deadline)).await;
        self.asked = None;
        answer.map_err(|error| inner.explain(error))
    }

    fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for Opening<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        self.shared.closed.store(true, Ordering::SeqCst);
        self.shared.replaying.store(false, Ordering::SeqCst);
        self.inner.broker.cancel_session(&self.shared.id);
        let waiting = self.asked.take();
        match (waiting, tokio::runtime::Handle::try_current()) {
            (Some((mut pending, deadline)), Ok(runtime)) => {
                let routes = self.inner.routes.clone();
                let shared = self.shared.clone();
                runtime.spawn(async move {
                    // Dropped here, answered or not, so a late answer is
                    // not waited for.
                    let _ = tokio::time::timeout_at(deadline, &mut pending.rx).await;
                    drop(pending);
                    if !shared.is_held() {
                        routes.unregister(&shared);
                    }
                });
            }
            // A selection still asked for gives the session up when it
            // lets go.
            _ if self.shared.is_held() => {}
            _ => self.inner.routes.unregister(&self.shared),
        }
    }
}

fn absolute(path: &Path) -> Result<PathBuf> {
    std::path::absolute(path)
        .map_err(|e| AcpError::Protocol(format!("cannot make {} absolute: {e}", path.display())))
}

fn setup_params(session_id: Option<&str>, config: &SessionConfig) -> Result<Value> {
    let cwd = absolute(&config.cwd)?;
    Ok(object(vec![
        (
            "sessionId",
            session_id.map(Value::from).unwrap_or(Value::Null),
        ),
        ("cwd", Value::from(cwd.display().to_string())),
        (
            "mcpServers",
            Value::Array(config.mcp_servers.iter().map(|s| s.to_wire()).collect()),
        ),
    ]))
}

/// Session routing: updates go to the session's channel, in order.
#[derive(Default)]
pub(crate) struct Routes {
    sessions: StdMutex<HashMap<String, Arc<SessionShared>>>,
    /// Told when a registration goes, for an opening waiting on it.
    released: Notify,
    orphans: StdMutex<Orphans>,
}

/// Updates for sessions not yet registered. An agent may stream for a new
/// session before answering `session/new`, so they are held while one is
/// being opened, and only then.
#[derive(Default)]
struct Orphans {
    /// `session/new` requests in flight.
    expected: usize,
    held: HashMap<String, Vec<SessionEvent>>,
    count: usize,
}

/// At most this many updates are held, across every unregistered session.
const ORPHAN_LIMIT: usize = 256;

fn lock<T>(mutex: &StdMutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

/// How a session is being opened.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Setup {
    New,
    Load,
    Resume,
}

/// A `session/new` in flight: while any is, updates for unknown sessions
/// are held for it. When the last goes, whatever is held goes too.
pub(crate) struct ExpectNew<'a> {
    routes: &'a Routes,
}

impl Drop for ExpectNew<'_> {
    fn drop(&mut self) {
        let mut orphans = lock(&self.routes.orphans);
        orphans.expected -= 1;
        if orphans.expected == 0 {
            orphans.held.clear();
            orphans.count = 0;
        }
    }
}

impl Routes {
    /// Hold updates for unknown sessions until the returned guard goes.
    pub fn expect_new(&self) -> ExpectNew<'_> {
        lock(&self.orphans).expected += 1;
        ExpectNew { routes: self }
    }

    /// Route `id`'s updates to a new session. Refused while `id` is open:
    /// replacing it would take the updates away from its handles, and a
    /// second handle would get a turn guard of its own. A registration
    /// still being let go of (a close in progress, or an abandoned load
    /// whose replay may still be arriving) is waited for, until `deadline`.
    ///
    /// Updates held for an unregistered `id` go to a new session (the
    /// agent may stream before answering `session/new`), and what they
    /// report is taken as the session's state. A loaded or resumed session
    /// is registered before it is asked for, so anything held for it is
    /// left over from an earlier one and is dropped.
    pub async fn register(
        &self,
        id: &str,
        setup: Setup,
        deadline: Instant,
    ) -> Result<Arc<SessionShared>> {
        loop {
            let released = self.released.notified();
            tokio::pin!(released);
            // Listening before looking, so a release in between is heard.
            released.as_mut().enable();
            if let Some(shared) = self.try_register(id, setup)? {
                return Ok(shared);
            }
            if tokio::time::timeout_at(deadline, released).await.is_err() {
                return Err(AcpError::SessionAlreadyOpen(id.to_string()));
            }
        }
    }

    /// Register `id`, or `None` while a closed registration still holds it.
    fn try_register(&self, id: &str, setup: Setup) -> Result<Option<Arc<SessionShared>>> {
        let mut sessions = lock(&self.sessions);
        if let Some(open) = sessions.get(id) {
            if open.closed.load(Ordering::SeqCst) {
                return Ok(None);
            }
            return Err(AcpError::SessionAlreadyOpen(id.to_string()));
        }
        let (tx, rx) = mpsc::unbounded_channel();
        let shared = Arc::new(SessionShared::new(
            id.to_string(),
            tx,
            rx,
            setup == Setup::Load,
        ));
        let held = {
            let mut orphans = lock(&self.orphans);
            let held = orphans.held.remove(id).unwrap_or_default();
            orphans.count -= held.len();
            held
        };
        if setup == Setup::New {
            for event in held {
                shared.observe(&event.update);
                let _ = shared.tx.send(event);
            }
        }
        sessions.insert(id.to_string(), shared.clone());
        Ok(Some(shared))
    }

    /// Stop routing to `shared`. Only that registration goes: a later one
    /// for the same id is left alone.
    pub fn unregister(&self, shared: &SessionShared) {
        let mut sessions = lock(&self.sessions);
        if sessions
            .get(&shared.id)
            .is_some_and(|open| std::ptr::eq(Arc::as_ptr(open), shared))
        {
            sessions.remove(&shared.id);
            drop(sessions);
            self.released.notify_waiters();
        }
    }

    /// The sessions open now, leaving out any being let go of.
    pub fn open_sessions(&self) -> Vec<Arc<SessionShared>> {
        lock(&self.sessions)
            .values()
            .filter(|shared| !shared.closed.load(Ordering::SeqCst))
            .cloned()
            .collect()
    }

    fn deliver(&self, session_id: &str, update: SessionUpdate, raw: Value) {
        let sessions = lock(&self.sessions);
        match sessions.get(session_id) {
            // Closed: nothing reads its updates any more, and they must not
            // reach a session opened under the same id later.
            Some(shared) if shared.closed.load(Ordering::SeqCst) => {}
            Some(shared) => {
                shared.observe(&update);
                let event = SessionEvent {
                    replayed: shared.replaying.load(Ordering::SeqCst),
                    update,
                    raw,
                };
                let _ = shared.tx.send(event);
            }
            None => {
                let mut orphans = lock(&self.orphans);
                if orphans.expected == 0 || orphans.count >= ORPHAN_LIMIT {
                    tracing::debug!(
                        target: "agent_framework::acp",
                        session = session_id,
                        "dropped an update for a session not open on this client"
                    );
                    return;
                }
                orphans.count += 1;
                orphans
                    .held
                    .entry(session_id.to_string())
                    .or_default()
                    .push(SessionEvent {
                        update,
                        raw,
                        replayed: false,
                    });
            }
        }
    }
}

struct ClientDispatcher {
    routes: Arc<Routes>,
    broker: Arc<PermissionBroker>,
    file_system: Option<Arc<dyn FileSystemAccess>>,
}

impl ClientDispatcher {
    fn file_request(
        &self,
        method: &str,
        params: Value,
    ) -> BoxFuture<'static, Result<Value, RpcError>> {
        let Some(fs) = self.file_system.clone() else {
            let error = RpcError::method_not_found(method);
            return Box::pin(async move { Err(error) });
        };
        let session = params
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let path = params
            .get("path")
            .and_then(Value::as_str)
            .map(PathBuf::from);
        let write = method == "fs/write_text_file";
        Box::pin(async move {
            let path = path.ok_or_else(|| RpcError::invalid_params("missing path"))?;
            if write {
                if !fs.can_write() {
                    return Err(RpcError::method_not_found("fs/write_text_file"));
                }
                let content = params
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| RpcError::invalid_params("missing content"))?;
                fs.write_text_file(&session, &path, content).await?;
                Ok(json!({}))
            } else {
                if !fs.can_read() {
                    return Err(RpcError::method_not_found("fs/read_text_file"));
                }
                let number = |key: &str| {
                    params
                        .get(key)
                        .and_then(Value::as_u64)
                        .and_then(|n| u32::try_from(n).ok())
                };
                let content = fs
                    .read_text_file(&session, &path, number("line"), number("limit"))
                    .await?;
                Ok(json!({"content": content}))
            }
        })
    }
}

impl Dispatcher for ClientDispatcher {
    fn notification(&self, method: &str, params: Value) {
        if method != "session/update" {
            tracing::debug!(target: "agent_framework::acp", method, "ignoring a notification");
            return;
        }
        let Some(session_id) = params.get("sessionId").and_then(Value::as_str) else {
            return;
        };
        let raw = params.get("update").cloned().unwrap_or(Value::Null);
        let update = SessionUpdate::from_value(raw.clone());
        self.broker.observe(session_id, &update);
        self.routes.deliver(session_id, update, raw);
    }

    fn request(&self, method: &str, params: Value) -> BoxFuture<'static, Result<Value, RpcError>> {
        match method {
            "session/request_permission" => self.broker.request(params),
            "fs/read_text_file" | "fs/write_text_file" => self.file_request(method, params),
            other => {
                let error = RpcError::method_not_found(other);
                Box::pin(async move { Err(error) })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn update(n: usize) -> (SessionUpdate, Value) {
        let raw = json!({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": n.to_string()}});
        (SessionUpdate::from_value(raw.clone()), raw)
    }

    fn held(routes: &Routes) -> usize {
        let orphans = lock(&routes.orphans);
        assert_eq!(
            orphans.count,
            orphans.held.values().map(Vec::len).sum::<usize>()
        );
        orphans.count
    }

    #[test]
    fn updates_for_unknown_sessions_are_held_only_while_one_is_being_opened() {
        let routes = Routes::default();
        let (u, raw) = update(0);
        routes.deliver("stray", u, raw);
        assert_eq!(held(&routes), 0, "nothing is being opened");

        let expecting = routes.expect_new();
        // However many sessions the agent names, the total held is bounded.
        for n in 0..ORPHAN_LIMIT * 3 {
            let (u, raw) = update(n);
            routes.deliver(&format!("s{n}"), u, raw);
        }
        assert_eq!(held(&routes), ORPHAN_LIMIT);
        drop(expecting);
        assert_eq!(
            held(&routes),
            0,
            "the last opening takes what is held with it"
        );
        assert!(lock(&routes.orphans).held.is_empty());
    }

    #[tokio::test]
    async fn a_new_session_takes_and_reads_what_was_held_for_it() {
        let routes = Routes::default();
        let expecting = routes.expect_new();
        let options = json!({"sessionUpdate": "config_option_update", "configOptions": [{
            "id": "model", "name": "Model", "category": "model", "type": "select",
            "currentValue": "m1", "options": [{"value": "m1", "name": "M1"}],
        }]});
        routes.deliver("s1", SessionUpdate::from_value(options.clone()), options);
        let deadline = Instant::now() + Duration::from_secs(1);
        let shared = routes.register("s1", Setup::New, deadline).await.unwrap();
        drop(expecting);
        assert_eq!(held(&routes), 0);
        assert!(shared.events.lock().await.try_recv().is_ok());
        assert_eq!(
            shared.reported(crate::SelectionKind::Model).as_deref(),
            Some("m1")
        );
    }
}
