//! A deterministic, credential-free ACP agent, for testing hosts.
//!
//! It speaks protocol version 1 on stdio and needs no network or sign-in.
//! The crate ships it as the `af-acp-fake-agent` binary; [`run`] is the
//! same agent, for a host binary that launches itself as its own agent (as
//! the repository's `acp_coding_router` example does).
//!
//! ```text
//! af-acp-fake-agent [--scenario NAME]...
//! ```
//!
//! It offers the models `fake-fast` and `fake-deep` and the modes `ask` and
//! `code`. Every prompt streams a thought and a message, announces one
//! `edit` tool call on `notes.txt` in the session's working directory, asks
//! permission for it, appends the prompt to the file if allowed, and ends
//! the turn. Like a real agent, it keeps its sessions on disk: each call it
//! completes is noted in `.af-fake-session-<id>` in the session's
//! directory, and `session/resume` in a later process reads them back. Call
//! ids carry the process id, so they are not reused across processes.
//! Scenarios change that, and combine:
//!
//! - `auth-required` — `session/new` fails with `auth_required` (-32000).
//! - `legacy-models` — models and modes in the older `models` / `modes`
//!   fields instead of config options.
//! - `model-exit` — the process exits while a model is being selected.
//! - `model-ignored` — model selections are accepted but not applied.
//! - `slow-select` — the first model selection is applied and answered
//!   300 ms after it arrives; later ones at once.
//! - `model-drift` — at the end of each prompt the agent goes back to its
//!   first model, and says so in a `config_option_update` (with
//!   `legacy-models`, a `current_model_update`).
//! - `replay-bug` — every prompt first re-asks permission for each call
//!   already completed (including those replayed by `session/load`), then
//!   asks for its new call twice at once.
//! - `slow` — after the first message, waits for `session/cancel`, unless
//!   the prompt starts with `quick`.
//! - `stops-reading` — stops reading its input once `session/new` is
//!   answered, as a wedged agent does.
//! - `chatty` — after the first message, streams a chunk every millisecond
//!   and never ends the turn, cancelled or not.
//! - `late` — answers each prompt half a second after its first message,
//!   and replays history for `session/load` half a second an update.
//! - `early-config` — `session/new` sends the session's config options in
//!   an update before answering, and leaves them out of the answer.
//! - `hung-shutdown` — ignores SIGTERM and the end of its input.
//! - `detached-helper` — `session/new` starts a helper in a session of its
//!   own that outlives `session/close`; its PID is appended to the file
//!   named by `AF_FAKE_HELPER_PIDFILE`.
//! - `no-close` — does not offer `session/close`.
//! - `no-resume` — offers neither `session/load` nor `session/resume`.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{oneshot, Notify};

const MODELS: [(&str, &str); 2] = [("fake-fast", "Fake Fast"), ("fake-deep", "Fake Deep")];
const MODES: [(&str, &str); 2] = [("ask", "Ask"), ("code", "Code")];

struct Session {
    cwd: PathBuf,
    model: String,
    mode: String,
    completed: Vec<String>,
}

struct Agent {
    scenarios: HashSet<String>,
    out: tokio::sync::Mutex<tokio::io::Stdout>,
    pending: Mutex<HashMap<u64, oneshot::Sender<Value>>>,
    next_request: AtomicU64,
    next_name: AtomicU64,
    sessions: Mutex<HashMap<String, Session>>,
    cancelled: Mutex<HashSet<String>>,
    cancel_notify: Notify,
    selections: AtomicU64,
}

type Reply = Result<Value, (i64, String)>;

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

/// Where a session's completed calls are kept between processes.
fn session_file(cwd: &std::path::Path, session_id: &str) -> PathBuf {
    cwd.join(format!(".af-fake-session-{session_id}"))
}

fn text(text: impl Into<String>) -> Value {
    json!({"type": "text", "text": text.into()})
}

impl Agent {
    fn has(&self, scenario: &str) -> bool {
        self.scenarios.contains(scenario)
    }

    fn name(&self, prefix: &str) -> String {
        format!(
            "{prefix}-{}",
            self.next_name.fetch_add(1, Ordering::SeqCst) + 1
        )
    }

    async fn write(&self, message: Value) {
        let mut out = self.out.lock().await;
        let mut line = message.to_string();
        line.push('\n');
        let _ = out.write_all(line.as_bytes()).await;
        let _ = out.flush().await;
    }

    async fn update(&self, session: &str, update: Value) {
        self.write(json!({
            "jsonrpc": "2.0",
            "method": "session/update",
            "params": {"sessionId": session, "update": update},
        }))
        .await;
    }

    async fn request(&self, method: &str, params: Value) -> Value {
        let id = self.next_request.fetch_add(1, Ordering::SeqCst) + 1000;
        let (tx, rx) = oneshot::channel();
        lock(&self.pending).insert(id, tx);
        self.write(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))
            .await;
        rx.await.unwrap_or(Value::Null)
    }

    /// Ask permission for `call`; returns the outcome object.
    async fn ask(&self, session: &str, call: &str, path: &str) -> Value {
        let reply = self
            .request(
                "session/request_permission",
                json!({
                    "sessionId": session,
                    "toolCall": {
                        "toolCallId": call,
                        "title": "Edit notes.txt",
                        "kind": "edit",
                        "status": "pending",
                        "rawInput": {"path": path},
                        "locations": [{"path": path}],
                        "_meta": {"fake": {"toolName": "write_file"}},
                    },
                    "options": [
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "allow-always", "name": "Always allow", "kind": "allow_always"},
                        {"optionId": "reject", "name": "Reject", "kind": "reject_once"},
                        {"optionId": "reject-always", "name": "Always reject", "kind": "reject_always"},
                    ],
                }),
            )
            .await;
        reply
            .pointer("/result/outcome")
            .cloned()
            .unwrap_or_else(|| json!({"outcome": "cancelled"}))
    }

    fn is_cancelled(&self, session: &str) -> bool {
        lock(&self.cancelled).contains(session)
    }

    fn config_options(&self, session: &Session) -> Value {
        let select = |id: &str, name: &str, current: &str, values: &[(&str, &str)]| {
            json!({
                "id": id, "name": name, "category": id, "type": "select",
                "currentValue": current,
                "options": values.iter().map(|(v, n)| json!({"value": v, "name": n})).collect::<Vec<_>>(),
            })
        };
        json!([
            select("model", "Model", &session.model, &MODELS),
            select("mode", "Mode", &session.mode, &MODES),
        ])
    }

    fn setup(&self, id: Option<&str>, session: &Session) -> Value {
        let mut setup = if self.has("legacy-models") {
            json!({
                "models": {
                    "currentModelId": session.model,
                    "availableModels": MODELS.iter().map(|(id, name)| json!({"modelId": id, "name": name})).collect::<Vec<_>>(),
                },
                "modes": {
                    "currentModeId": session.mode,
                    "availableModes": MODES.iter().map(|(id, name)| json!({"id": id, "name": name})).collect::<Vec<_>>(),
                },
            })
        } else {
            json!({"configOptions": self.config_options(session)})
        };
        if let Some(id) = id {
            setup["sessionId"] = json!(id);
        }
        setup
    }

    fn open(&self, id: &str, params: &Value) -> Value {
        let session = Session {
            cwd: PathBuf::from(params.get("cwd").and_then(Value::as_str).unwrap_or(".")),
            model: MODELS[0].0.to_string(),
            mode: MODES[0].0.to_string(),
            completed: Vec::new(),
        };
        let setup = self.setup(None, &session);
        lock(&self.sessions).insert(id.to_string(), session);
        setup
    }

    async fn handle(&self, method: &str, params: Value) -> Reply {
        let session_id = params
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        match method {
            "initialize" => {
                let resumable = !self.has("no-resume");
                let mut session_capabilities = json!({});
                if !self.has("no-close") {
                    session_capabilities["close"] = json!({});
                }
                if resumable {
                    session_capabilities["resume"] = json!({});
                }
                Ok(json!({
                    "protocolVersion": 1,
                    "agentInfo": {"name": "af-acp-fake-agent", "version": env!("CARGO_PKG_VERSION")},
                    "agentCapabilities": {
                        "loadSession": resumable,
                        "sessionCapabilities": session_capabilities,
                    },
                    "authMethods": [{"id": "fake-login", "name": "Fake login"}],
                }))
            }
            "authenticate" => Ok(json!({})),
            "session/new" => {
                if self.has("auth-required") {
                    return Err((-32000, "Authentication required".into()));
                }
                let id = self.name("fake-session");
                let mut setup = self.open(&id, &params);
                setup["sessionId"] = json!(id);
                if self.has("early-config") {
                    if let Some(options) = setup
                        .as_object_mut()
                        .and_then(|s| s.remove("configOptions"))
                    {
                        self.update(
                            &id,
                            json!({"sessionUpdate": "config_option_update", "configOptions": options}),
                        )
                        .await;
                    }
                }
                if self.has("detached-helper") {
                    spawn_helper();
                }
                Ok(setup)
            }
            "session/load" => {
                let setup = self.open(&session_id, &params);
                for update in [
                    json!({"sessionUpdate": "user_message_chunk", "content": text("Earlier request")}),
                    json!({"sessionUpdate": "agent_message_chunk", "content": text("Earlier answer")}),
                    json!({
                        "sessionUpdate": "tool_call", "toolCallId": "call-replayed",
                        "title": "Edit notes.txt", "kind": "edit", "status": "completed",
                    }),
                ] {
                    self.update(&session_id, update).await;
                    if self.has("late") {
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                }
                if let Some(session) = lock(&self.sessions).get_mut(&session_id) {
                    session.completed.push("call-replayed".into());
                }
                Ok(setup)
            }
            "session/resume" => {
                let setup = self.open(&session_id, &params);
                if let Some(session) = lock(&self.sessions).get_mut(&session_id) {
                    let kept = std::fs::read_to_string(session_file(&session.cwd, &session_id))
                        .unwrap_or_default();
                    session
                        .completed
                        .extend(kept.lines().filter(|l| !l.is_empty()).map(str::to_string));
                }
                Ok(setup)
            }
            "session/set_config_option" => {
                let config = params
                    .get("configId")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let value = params
                    .get("value")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if config == "model" && self.has("model-exit") {
                    std::process::exit(3);
                }
                if config == "model"
                    && self.has("slow-select")
                    && self.selections.fetch_add(1, Ordering::SeqCst) == 0
                {
                    tokio::time::sleep(Duration::from_millis(300)).await;
                }
                let mut sessions = lock(&self.sessions);
                let session = sessions
                    .get_mut(&session_id)
                    .ok_or((-32002, "no such session".to_string()))?;
                match config {
                    "model" if MODELS.iter().any(|(m, _)| *m == value) => {
                        if !self.has("model-ignored") {
                            session.model = value.to_string();
                        }
                    }
                    "mode" if MODES.iter().any(|(m, _)| *m == value) => {
                        session.mode = value.to_string();
                    }
                    _ => return Err((-32602, format!("invalid {config}: {value}"))),
                }
                Ok(json!({"configOptions": self.config_options(session)}))
            }
            "session/set_model" | "session/set_mode" => {
                let mut sessions = lock(&self.sessions);
                let session = sessions
                    .get_mut(&session_id)
                    .ok_or((-32002, "no such session".to_string()))?;
                if let Some(model) = params.get("modelId").and_then(Value::as_str) {
                    if !self.has("model-ignored") {
                        session.model = model.to_string();
                    }
                }
                if let Some(mode) = params.get("modeId").and_then(Value::as_str) {
                    session.mode = mode.to_string();
                }
                Ok(json!({}))
            }
            "session/prompt" => self.prompt(&session_id, &params).await,
            "session/close" => {
                lock(&self.sessions).remove(&session_id);
                // Deliberately leaves any helper running, as some providers do.
                Ok(json!({}))
            }
            other => Err((-32601, format!("method not found: {other}"))),
        }
    }

    async fn prompt(&self, session_id: &str, params: &Value) -> Reply {
        lock(&self.cancelled).remove(session_id);
        let request = params
            .pointer("/prompt/0/text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let (cwd, completed, model) = {
            let sessions = lock(&self.sessions);
            let session = sessions
                .get(session_id)
                .ok_or((-32002, "no such session".to_string()))?;
            (
                session.cwd.clone(),
                session.completed.clone(),
                session.model.clone(),
            )
        };
        let cancelled = || Ok(json!({"stopReason": "cancelled"}));
        let message = self.name("msg");
        self.update(session_id, json!({"sessionUpdate": "agent_thought_chunk", "content": text("Planning the change."), "messageId": self.name("thought")})).await;
        self.update(session_id, json!({"sessionUpdate": "agent_message_chunk", "content": text(format!("[{model}] Working on: {request}")), "messageId": message})).await;
        if self.has("chatty") {
            loop {
                self.update(session_id, json!({"sessionUpdate": "agent_message_chunk", "content": text("."), "messageId": message})).await;
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        }
        if self.has("slow") && !request.starts_with("quick") {
            let waited = tokio::time::timeout(Duration::from_secs(60), async {
                loop {
                    // Created before the check, so a cancel in between is not missed.
                    let notified = self.cancel_notify.notified();
                    if self.is_cancelled(session_id) {
                        break;
                    }
                    notified.await;
                }
            })
            .await;
            if waited.is_ok() {
                return cancelled();
            }
        }
        if self.has("late") {
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        let notes = cwd.join("notes.txt");
        let path = notes.display().to_string();
        let call = self.name(&format!("call-{}", std::process::id()));
        self.update(
            session_id,
            json!({
                "sessionUpdate": "tool_call", "toolCallId": call, "title": "Edit notes.txt",
                "kind": "edit", "status": "pending", "rawInput": {"path": path},
                "locations": [{"path": path}],
            }),
        )
        .await;
        if self.has("replay-bug") {
            for done in &completed {
                let outcome = self.ask(session_id, done, &path).await;
                let answer = outcome
                    .get("optionId")
                    .and_then(Value::as_str)
                    .unwrap_or("cancelled");
                self.update(session_id, json!({"sessionUpdate": "agent_message_chunk", "content": text(format!(" [re-asked {done}: {answer}]")), "messageId": message})).await;
            }
        }
        let outcome = if self.has("replay-bug") {
            let (first, second) = tokio::join!(
                self.ask(session_id, &call, &path),
                self.ask(session_id, &call, &path)
            );
            if first != second {
                return Err((
                    -32603,
                    format!("duplicate requests disagreed: {first} vs {second}"),
                ));
            }
            first
        } else {
            self.ask(session_id, &call, &path).await
        };
        if self.is_cancelled(session_id)
            || outcome.get("outcome").and_then(Value::as_str) != Some("selected")
        {
            self.update(session_id, json!({"sessionUpdate": "tool_call_update", "toolCallId": call, "status": "failed"})).await;
            return cancelled();
        }
        let option = outcome
            .get("optionId")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if option.starts_with("allow") {
            let before = std::fs::read_to_string(&notes).unwrap_or_default();
            let after = format!("{before}{request}\n");
            if let Err(error) = std::fs::write(&notes, &after) {
                return Err((-32603, format!("write failed: {error}")));
            }
            self.update(session_id, json!({
                "sessionUpdate": "tool_call_update", "toolCallId": call, "status": "completed",
                "content": [{"type": "diff", "path": path, "oldText": before, "newText": after}],
            })).await;
            if let Some(session) = lock(&self.sessions).get_mut(session_id) {
                session.completed.push(call.clone());
                let file = session_file(&session.cwd, session_id);
                let mut kept = std::fs::read_to_string(&file).unwrap_or_default();
                kept.push_str(&format!("{call}\n"));
                let _ = std::fs::write(file, kept);
            }
            self.update(session_id, json!({"sessionUpdate": "agent_message_chunk", "content": text(" Edited notes.txt."), "messageId": message})).await;
        } else {
            self.update(session_id, json!({"sessionUpdate": "tool_call_update", "toolCallId": call, "status": "failed"})).await;
            self.update(session_id, json!({"sessionUpdate": "agent_message_chunk", "content": text(" Permission refused; notes.txt unchanged."), "messageId": message})).await;
        }
        if self.has("model-drift") {
            let options = lock(&self.sessions).get_mut(session_id).map(|session| {
                session.model = MODELS[0].0.to_string();
                self.config_options(session)
            });
            let report = if self.has("legacy-models") {
                json!({"sessionUpdate": "current_model_update", "currentModelId": MODELS[0].0})
            } else {
                json!({"sessionUpdate": "config_option_update", "configOptions": options})
            };
            if options.is_some() {
                self.update(session_id, report).await;
            }
        }
        Ok(json!({
            "stopReason": "end_turn",
            "usage": {"inputTokens": 12, "outputTokens": 34, "totalTokens": 46},
        }))
    }

    fn notified(&self, method: &str, params: &Value) {
        if method == "session/cancel" {
            if let Some(id) = params.get("sessionId").and_then(Value::as_str) {
                lock(&self.cancelled).insert(id.to_string());
                self.cancel_notify.notify_waiters();
            }
        }
    }
}

/// Start a helper in a session of its own, as a daemonising tool does.
fn spawn_helper() {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let mut command = std::process::Command::new("sleep");
        command
            .arg("600")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        // SAFETY: setsid is async-signal-safe and touches no memory of ours.
        unsafe {
            command.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        if let Ok(child) = command.spawn() {
            if let Some(file) = std::env::var_os("AF_FAKE_HELPER_PIDFILE") {
                use std::io::Write;
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(file)
                {
                    let _ = writeln!(f, "{}", child.id());
                }
            }
            // Not waited for: it is meant to outlive this process.
            std::mem::forget(child);
        }
    }
}

/// Run the agent on this process's stdin and stdout until its input ends,
/// with the command-line `args` (`--scenario NAME`, repeated), and return
/// the exit code. Builds its own single-threaded runtime, so call it from a
/// plain `fn main`, not from inside one.
pub fn run<I, S>(args: I) -> i32
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut scenarios = HashSet::new();
    let mut args = args.into_iter().map(Into::into);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--scenario" => {
                if let Some(name) = args.next() {
                    scenarios.insert(name);
                }
            }
            "--help" | "-h" => {
                println!(
                    "af-acp-fake-agent [--scenario NAME]...  (see agent_framework_acp::fake_agent)"
                );
                return 0;
            }
            other => {
                eprintln!("unknown argument: {other}");
                return 2;
            }
        }
    }
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(e) => {
            eprintln!("af-acp-fake-agent: {e}");
            return 1;
        }
    };
    runtime.block_on(serve(scenarios));
    0
}

async fn serve(scenarios: HashSet<String>) {
    let hung = scenarios.contains("hung-shutdown");
    #[cfg(unix)]
    if hung {
        // SAFETY: installs SIG_IGN for SIGTERM; no handler code runs.
        unsafe {
            libc::signal(libc::SIGTERM, libc::SIG_IGN);
        }
    }
    let agent = Arc::new(Agent {
        scenarios,
        out: tokio::sync::Mutex::new(tokio::io::stdout()),
        pending: Mutex::new(HashMap::new()),
        next_request: AtomicU64::new(0),
        next_name: AtomicU64::new(0),
        sessions: Mutex::new(HashMap::new()),
        cancelled: Mutex::new(HashSet::new()),
        cancel_notify: Notify::new(),
        selections: AtomicU64::new(0),
    });
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        match (
            message.get("method").and_then(Value::as_str),
            message.get("id").filter(|id| !id.is_null()),
        ) {
            (Some("session/new"), Some(id)) if agent.has("stops-reading") => {
                let reply = agent.handle("session/new", params).await;
                let message = match reply {
                    Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
                    Err((code, text)) => {
                        json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": text}})
                    }
                };
                agent.write(message).await;
                // Input is left unread from here on; SIGTERM still ends it.
                std::future::pending::<()>().await;
            }
            (Some(method), Some(id)) => {
                let agent = agent.clone();
                let method = method.to_string();
                let id = id.clone();
                tokio::spawn(async move {
                    let reply = agent.handle(&method, params).await;
                    let message = match reply {
                        Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
                        Err((code, text)) => {
                            json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": text}})
                        }
                    };
                    agent.write(message).await;
                });
            }
            (Some(method), None) => agent.notified(method, &params),
            (None, Some(id)) => {
                if let Some(tx) = id.as_u64().and_then(|id| lock(&agent.pending).remove(&id)) {
                    let _ = tx.send(message.clone());
                }
            }
            (None, None) => {}
        }
    }
    if hung {
        loop {
            tokio::time::sleep(Duration::from_secs(3600)).await;
        }
    }
}
