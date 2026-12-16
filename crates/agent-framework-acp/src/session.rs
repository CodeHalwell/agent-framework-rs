//! [`AcpSession`]: one conversation with the agent, and its prompt turns.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::task::{Context, Poll};

use futures::{Stream, StreamExt};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot, Mutex, OwnedMutexGuard};
use tokio::task::JoinHandle;
use tokio::time::{Instant, Sleep};

use crate::client::{AcpClient, ClientInner, Routes};
use crate::error::{AcpError, Result, SelectionKind};
use crate::permissions::PermissionRecord;
use crate::rpc::{PendingResponse, Response};
use crate::schema::{
    ContentBlock, LegacyModelState, McpServer, SessionConfigOption, SessionModeState, SessionSetup,
    SessionUpdate, StopReason,
};

/// How to set up a session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionConfig {
    /// The workspace the agent works in. Made absolute before it is sent.
    pub cwd: PathBuf,
    /// MCP servers for the agent to connect to.
    pub mcp_servers: Vec<McpServer>,
    /// The exact model to select. It must be one the agent offers; nothing
    /// close is substituted.
    pub model: Option<String>,
    /// The mode to select.
    pub mode: Option<String>,
}

impl SessionConfig {
    /// A session in `cwd` with the agent's default model and mode.
    pub fn new(cwd: impl Into<PathBuf>) -> Self {
        Self {
            cwd: cwd.into(),
            mcp_servers: Vec::new(),
            model: None,
            mode: None,
        }
    }

    /// Select this exact model.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Select this mode.
    pub fn mode(mut self, mode: impl Into<String>) -> Self {
        self.mode = Some(mode.into());
        self
    }

    /// Add an MCP server.
    pub fn mcp_server(mut self, server: McpServer) -> Self {
        self.mcp_servers.push(server);
        self
    }
}

/// One choice on offer (a model or a mode).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Choice {
    /// The id to select it by.
    pub id: String,
    /// A display name.
    pub name: String,
    /// A description.
    pub description: Option<String>,
}

/// The choices the agent offers for a model or a mode, and the one it
/// reports in effect.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Catalog {
    /// What the agent reports in effect.
    pub current: Option<String>,
    /// What it offers.
    pub available: Vec<Choice>,
}

impl Catalog {
    /// The ids on offer.
    pub fn ids(&self) -> Vec<String> {
        self.available.iter().map(|c| c.id.clone()).collect()
    }

    /// Whether `id` is on offer, exactly.
    pub fn offers(&self, id: &str) -> bool {
        self.available.iter().any(|c| c.id == id)
    }
}

/// One update from the agent.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionEvent {
    /// The update.
    pub update: SessionUpdate,
    /// The update as sent.
    pub raw: Value,
    /// Whether this is history the agent replayed while loading the
    /// session, rather than new work. Replayed tool calls have already run.
    pub replayed: bool,
}

/// How closing a session went.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "outcome", content = "detail")]
pub enum CloseOutcome {
    /// The agent acknowledged `session/close`. Its helpers may still be
    /// running; the client's shutdown stops them.
    Acknowledged,
    /// The agent does not offer `session/close`.
    NotSupported,
    /// The agent failed or did not answer.
    Failed(String),
    /// The session was already closed.
    AlreadyClosed,
}

/// How a prompt turn ended.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TurnOutcome {
    /// Why the agent stopped.
    pub stop_reason: StopReason,
    /// Token usage, as the agent reported it.
    pub usage: Option<Value>,
    /// Whether the turn hit [`Timeouts::prompt`](crate::Timeouts::prompt)
    /// and was cancelled.
    pub timed_out: bool,
    /// The model the agent reported in effect when the turn ended.
    pub reported_model: Option<String>,
    /// The response as sent.
    pub raw: Value,
}

/// Where a model or mode selection made through this client stands.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub enum SelectionStatus {
    /// Nothing has been selected through this client.
    #[default]
    Unset,
    /// Selected, and the agent reports it in effect.
    Confirmed(String),
    /// Accepted by an agent that answers with nothing to check (the older
    /// `session/set_model` and `session/set_mode`) and has reported nothing
    /// since. Prompts run on it; once the agent reports the selection it is
    /// confirmed, and once it reports anything else prompts are refused.
    Accepted(String),
    /// Failed, interrupted, or reported not applied: prompts are refused
    /// until a selection succeeds.
    Failed(AcpError),
}

#[derive(Debug, Default)]
pub(crate) struct SessionState {
    config_options: Vec<SessionConfigOption>,
    legacy_models: Option<LegacyModelState>,
    legacy_modes: Option<SessionModeState>,
    model: SelectionStatus,
    mode: SelectionStatus,
    /// How many times the agent has reported each kind's value, model
    /// first: a report that arrives while a selection is asked for is
    /// its answer, whatever the method returned.
    reports: [u64; 2],
}

fn slot(kind: SelectionKind) -> usize {
    match kind {
        SelectionKind::Model => 0,
        SelectionKind::Mode => 1,
    }
}

/// How a choice is set.
enum Via {
    Config(String),
    LegacyModel,
    LegacyMode,
}

impl SessionState {
    fn catalog(&self, kind: SelectionKind) -> Option<(Catalog, Via)> {
        let option = self.config_options.iter().find(|o| match kind {
            SelectionKind::Model => o.is_model(),
            SelectionKind::Mode => o.is_mode(),
        });
        if let Some(option) = option.filter(|o| o.kind == "select" || !o.options.is_empty()) {
            let catalog = Catalog {
                current: option.current().map(str::to_string),
                available: option
                    .values()
                    .into_iter()
                    .map(|v| Choice {
                        id: v.value,
                        name: v.name,
                        description: v.description,
                    })
                    .collect(),
            };
            return Some((catalog, Via::Config(option.id.clone())));
        }
        match kind {
            SelectionKind::Model => self.legacy_models.as_ref().map(|m| {
                (
                    Catalog {
                        current: Some(m.current_model_id.clone()).filter(|s| !s.is_empty()),
                        available: m
                            .available_models
                            .iter()
                            .map(|info| Choice {
                                id: info.model_id.clone(),
                                name: info.name.clone(),
                                description: info.description.clone(),
                            })
                            .collect(),
                    },
                    Via::LegacyModel,
                )
            }),
            SelectionKind::Mode => self.legacy_modes.as_ref().map(|m| {
                (
                    Catalog {
                        current: Some(m.current_mode_id.clone()).filter(|s| !s.is_empty()),
                        available: m
                            .available_modes
                            .iter()
                            .map(|mode| Choice {
                                id: mode.id.clone(),
                                name: mode.name.clone(),
                                description: mode.description.clone(),
                            })
                            .collect(),
                    },
                    Via::LegacyMode,
                )
            }),
        }
    }

    fn selection(&self, kind: SelectionKind) -> &SelectionStatus {
        match kind {
            SelectionKind::Model => &self.model,
            SelectionKind::Mode => &self.mode,
        }
    }

    fn selection_mut(&mut self, kind: SelectionKind) -> &mut SelectionStatus {
        match kind {
            SelectionKind::Model => &mut self.model,
            SelectionKind::Mode => &mut self.mode,
        }
    }

    /// The agent has just reported `kind`'s value: a selection it accepted
    /// without confirming is confirmed by the report, or found not applied.
    fn note_report(&mut self, kind: SelectionKind) {
        self.reports[slot(kind)] += 1;
        let SelectionStatus::Accepted(requested) = self.selection(kind) else {
            return;
        };
        let requested = requested.clone();
        let reported = self.catalog(kind).and_then(|(c, _)| c.current);
        *self.selection_mut(kind) = if reported.as_deref() == Some(requested.as_str()) {
            SelectionStatus::Confirmed(requested)
        } else {
            SelectionStatus::Failed(AcpError::SelectionNotApplied {
                kind,
                requested,
                reported,
            })
        };
    }
}

/// What a session's handles share with the connection's router.
pub(crate) struct SessionShared {
    pub id: String,
    pub tx: mpsc::UnboundedSender<SessionEvent>,
    pub events: Arc<Mutex<mpsc::UnboundedReceiver<SessionEvent>>>,
    pub replaying: AtomicBool,
    pub closed: AtomicBool,
    /// Held for a selection, so they run one at a time, and by a prompt
    /// until it is sent.
    selecting: Arc<Mutex<()>>,
    state: StdMutex<SessionState>,
}

fn lock<T>(mutex: &StdMutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

impl SessionShared {
    pub fn new(
        id: String,
        tx: mpsc::UnboundedSender<SessionEvent>,
        rx: mpsc::UnboundedReceiver<SessionEvent>,
        replaying: bool,
    ) -> Self {
        Self {
            id,
            tx,
            events: Arc::new(Mutex::new(rx)),
            replaying: AtomicBool::new(replaying),
            closed: AtomicBool::new(false),
            selecting: Arc::new(Mutex::new(())),
            state: StdMutex::new(SessionState::default()),
        }
    }

    pub fn apply_setup(&self, setup: &SessionSetup) {
        let mut state = lock(&self.state);
        if let Some(options) = &setup.config_options {
            state.config_options = options.clone();
        }
        if let Some(models) = &setup.models {
            state.legacy_models = Some(models.clone());
        }
        if let Some(modes) = &setup.modes {
            state.legacy_modes = Some(modes.clone());
        }
    }

    /// Keep what the agent reports in effect up to date.
    pub fn observe(&self, update: &SessionUpdate) {
        let mut state = lock(&self.state);
        match update {
            SessionUpdate::ConfigOptionUpdate { config_options } => {
                state.config_options = config_options.clone();
            }
            SessionUpdate::CurrentModeUpdate { current_mode_id } => {
                if let Some(modes) = &mut state.legacy_modes {
                    modes.current_mode_id = current_mode_id.clone();
                }
            }
            SessionUpdate::Other { kind, raw } if kind == "current_model_update" => {
                if let (Some(models), Some(id)) = (
                    &mut state.legacy_models,
                    raw.get("currentModelId").and_then(Value::as_str),
                ) {
                    models.current_model_id = id.to_string();
                }
            }
            _ => return,
        }
        // What the update reports: a value is reported by the kind of
        // update the session's catalog for it is read from.
        for kind in [SelectionKind::Model, SelectionKind::Mode] {
            let reports = matches!(
                (update, state.catalog(kind)),
                (
                    SessionUpdate::ConfigOptionUpdate { .. },
                    Some((_, Via::Config(_)))
                ) | (
                    SessionUpdate::CurrentModeUpdate { .. },
                    Some((_, Via::LegacyMode))
                ) | (SessionUpdate::Other { .. }, Some((_, Via::LegacyModel)))
            );
            if reports {
                state.note_report(kind);
            }
        }
    }

    pub(crate) fn reported(&self, kind: SelectionKind) -> Option<String> {
        lock(&self.state).catalog(kind).and_then(|(c, _)| c.current)
    }

    /// Hold the session for a turn or a selection, which run one at a
    /// time.
    fn hold(self: &Arc<Self>, routes: &Arc<Routes>) -> Result<TurnGuard> {
        let events = self
            .events
            .clone()
            .try_lock_owned()
            .map_err(|_| AcpError::TurnInProgress)?;
        Ok(TurnGuard {
            events: Some(events),
            shared: self.clone(),
            routes: routes.clone(),
        })
    }

    /// Whether a turn or a selection holds the session.
    pub(crate) fn is_held(&self) -> bool {
        self.events.try_lock().is_err()
    }
}

/// A session held for a turn or a selection. Let go of once the session
/// is closed, it gives up the session's registration: a close leaves that
/// to whatever holds the session, so its id cannot be opened again while
/// the agent may still be sending for this one.
pub(crate) struct TurnGuard {
    events: Option<OwnedMutexGuard<mpsc::UnboundedReceiver<SessionEvent>>>,
    shared: Arc<SessionShared>,
    routes: Arc<Routes>,
}

impl std::ops::Deref for TurnGuard {
    type Target = mpsc::UnboundedReceiver<SessionEvent>;

    fn deref(&self) -> &Self::Target {
        self.events.as_ref().expect("held until dropped")
    }
}

impl std::ops::DerefMut for TurnGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.events.as_mut().expect("held until dropped")
    }
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        // Let go of before looking, so that of this and a close finding
        // the session held, one at least gives up the registration.
        drop(self.events.take());
        if self.shared.closed.load(Ordering::SeqCst) {
            self.routes.unregister(&self.shared);
        }
    }
}

/// Close one session: `session/close` where supported, answering its
/// pending permission requests `cancelled` first, and cancelling a turn
/// still running.
pub(crate) async fn close_shared(inner: &ClientInner, shared: &SessionShared) -> CloseOutcome {
    if shared.closed.swap(true, Ordering::SeqCst) {
        return CloseOutcome::AlreadyClosed;
    }
    // Unregistered however this ends, the caller letting go included, so
    // the id can be loaded or resumed again; or, while a turn or a
    // selection holds the session, when that lets go.
    let _unregister = Unregister { inner, shared };
    inner.broker.cancel_session(&shared.id);
    // Not every agent closes sessions, and one that does may not stop a
    // turn for it: the turn is cancelled as the protocol says to.
    if shared.is_held() && !inner.rpc.is_closed() {
        let notify = inner
            .rpc
            .notify("session/cancel", json!({"sessionId": shared.id}));
        let _ = tokio::time::timeout(inner.timeouts.cancel_grace, notify).await;
    }
    let outcome = if inner.init.agent_capabilities.supports_close() && !inner.rpc.is_closed() {
        match inner
            .rpc
            .request(
                "session/close",
                json!({"sessionId": shared.id}),
                Some(inner.timeouts.request),
            )
            .await
        {
            Ok(_) => CloseOutcome::Acknowledged,
            Err(error) => CloseOutcome::Failed(error.to_string()),
        }
    } else if inner.init.agent_capabilities.supports_close() {
        CloseOutcome::Failed("the connection had already closed".into())
    } else {
        CloseOutcome::NotSupported
    };
    outcome
}

/// Takes a closing session's registration away when dropped.
struct Unregister<'a> {
    inner: &'a ClientInner,
    shared: &'a SessionShared,
}

impl Drop for Unregister<'_> {
    fn drop(&mut self) {
        // Held, the session is given up by its holder when that lets go.
        if !self.shared.is_held() {
            self.inner.routes.unregister(self.shared);
        }
    }
}

/// A selection being asked for. Let go of before the agent answers, it
/// keeps the session until the answer comes or the request's deadline
/// passes: the request may still change what the agent has, so no other
/// selection or turn may start on the strength of what is known now.
struct Selecting {
    gate: Option<OwnedMutexGuard<()>>,
    turn: Option<TurnGuard>,
    asked: Option<(PendingResponse, Instant)>,
}

impl Drop for Selecting {
    fn drop(&mut self) {
        let Some((mut pending, deadline)) = self.asked.take() else {
            return;
        };
        let (gate, turn) = (self.gate.take(), self.turn.take());
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(async move {
                let _ = tokio::time::timeout_at(deadline, &mut pending.rx).await;
                drop(pending);
                drop(turn);
                drop(gate);
            });
        }
    }
}

/// A session with the agent. Cheap to clone.
#[derive(Clone)]
pub struct AcpSession {
    shared: Arc<SessionShared>,
    client: AcpClient,
}

impl std::fmt::Debug for AcpSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AcpSession")
            .field("id", &self.shared.id)
            .finish_non_exhaustive()
    }
}

impl AcpSession {
    pub(crate) fn new(shared: Arc<SessionShared>, client: AcpClient) -> Self {
        Self { shared, client }
    }

    /// The session id, to load or resume it later.
    pub fn id(&self) -> &str {
        &self.shared.id
    }

    /// The client this session runs on.
    pub fn client(&self) -> &AcpClient {
        &self.client
    }

    /// The models the agent offers, if it offers a choice.
    pub fn models(&self) -> Option<Catalog> {
        lock(&self.shared.state)
            .catalog(SelectionKind::Model)
            .map(|(c, _)| c)
    }

    /// The modes the agent offers, if any.
    pub fn modes(&self) -> Option<Catalog> {
        lock(&self.shared.state)
            .catalog(SelectionKind::Mode)
            .map(|(c, _)| c)
    }

    /// The model the agent reports in effect.
    pub fn reported_model(&self) -> Option<String> {
        self.shared.reported(SelectionKind::Model)
    }

    /// The model this client selected and the agent confirmed. A model
    /// the agent only accepted is not here: see [`AcpSession::selection`].
    pub fn selected_model(&self) -> Option<String> {
        match &lock(&self.shared.state).model {
            SelectionStatus::Confirmed(id) => Some(id.clone()),
            _ => None,
        }
    }

    /// Where the selection of `kind` made through this client stands.
    pub fn selection(&self, kind: SelectionKind) -> SelectionStatus {
        lock(&self.shared.state).selection(kind).clone()
    }

    /// The tool calls the agent has reported finished in this session, on
    /// this connection or remembered from an earlier one, sorted. Kept by
    /// a host that resumes the session later (see
    /// [`AcpClient::remember_finished_calls`]).
    pub fn finished_calls(&self) -> Vec<String> {
        self.client.inner.broker.finished_calls(&self.shared.id)
    }

    /// Every permission request answered in this session, in order.
    pub fn permission_log(&self) -> Vec<PermissionRecord> {
        self.client.inner.broker.log(&self.shared.id)
    }

    /// Refuse to act through a closed handle: the same id may since have
    /// been loaded or resumed, and is no longer this handle's to change.
    fn ensure_open(&self) -> Result<()> {
        self.client.inner.ensure_open()?;
        if self.shared.closed.load(Ordering::SeqCst) {
            return Err(AcpError::SessionClosed(self.shared.id.clone()));
        }
        Ok(())
    }

    pub(crate) async fn apply(&self, config: &SessionConfig) -> Result<()> {
        if let Some(mode) = &config.mode {
            self.select_mode(mode).await?;
        }
        if let Some(model) = &config.model {
            self.select_model(model).await?;
        }
        Ok(())
    }

    /// Select exactly `model`. Fails with
    /// [`AcpError::UnsupportedSelection`] if the agent does not offer it
    /// (or offers no choice), and with [`AcpError::SelectionNotApplied`] if
    /// it reports something else. Selections on a session, from any of its
    /// handles, run one at a time, and not while a turn runs
    /// ([`AcpError::TurnInProgress`]). Once the session is closed they fail
    /// with [`AcpError::SessionClosed`].
    ///
    /// If the call fails or is let go of before the agent answers, the
    /// session refuses prompts until a selection succeeds. One let go of
    /// keeps the session until the agent answers it or its deadline
    /// passes, so a later selection cannot be overtaken by it.
    ///
    /// Where the agent offers config options, its answer reports what is in
    /// effect and that report is the confirmation. Agents that offer only
    /// the older `models` / `modes` fields answer `session/set_model` and
    /// `session/set_mode` with nothing to check: there a selection is
    /// [`SelectionStatus::Accepted`] until the agent reports the value.
    /// Either way, once the agent reports something other than the
    /// selection, the next prompt is refused.
    pub async fn select_model(&self, model: &str) -> Result<()> {
        self.select(SelectionKind::Model, model).await
    }

    /// Select `mode`, on the same terms as [`AcpSession::select_model`].
    pub async fn select_mode(&self, mode: &str) -> Result<()> {
        self.select(SelectionKind::Mode, mode).await
    }

    async fn select(&self, kind: SelectionKind, requested: &str) -> Result<()> {
        let inner = &self.client.inner;
        self.ensure_open()?;
        // One at a time: what one selection's answer confirms is then what
        // the agent has, with no other request outstanding to change it.
        let gate = self.shared.selecting.clone().lock_owned().await;
        self.ensure_open()?;
        // Not while a turn runs: it started on the choices then in effect,
        // and keeps them to the end.
        let turn = self.shared.hold(&inner.routes)?;
        let found = lock(&self.shared.state).catalog(kind);
        let Some((catalog, via)) = found else {
            return Err(AcpError::UnsupportedSelection {
                kind,
                requested: requested.to_string(),
                available: Vec::new(),
            });
        };
        if !catalog.offers(requested) {
            return Err(AcpError::UnsupportedSelection {
                kind,
                requested: requested.to_string(),
                available: catalog.ids(),
            });
        }
        let (method, params) = match &via {
            Via::Config(config_id) => (
                "session/set_config_option",
                json!({"sessionId": self.shared.id, "configId": config_id, "value": requested}),
            ),
            Via::LegacyModel => (
                "session/set_model",
                json!({"sessionId": self.shared.id, "modelId": requested}),
            ),
            Via::LegacyMode => (
                "session/set_mode",
                json!({"sessionId": self.shared.id, "modeId": requested}),
            ),
        };
        // Until the agent answers, what is in effect is unknown. Recorded
        // before the request, so a caller that abandons this call (drops
        // the future) leaves the session refusing prompts, not trusting a
        // selection the agent may since have changed.
        let (previous, reports_before) = {
            let mut state = lock(&self.shared.state);
            let previous = std::mem::replace(
                state.selection_mut(kind),
                SelectionStatus::Failed(AcpError::SelectionInterrupted {
                    kind,
                    requested: requested.to_string(),
                    reason: "the call was abandoned before the agent answered".into(),
                }),
            );
            (previous, state.reports[slot(kind)])
        };
        let mut flight = Selecting {
            gate: Some(gate),
            turn: Some(turn),
            asked: None,
        };
        let deadline = Instant::now() + inner.timeouts.request;
        let sent = tokio::time::timeout_at(deadline, inner.rpc.send_request(method, params))
            .await
            .unwrap_or_else(|_| Err(AcpError::Timeout(method.to_string())));
        let result = match sent {
            Ok(pending) => {
                let (pending, _) = flight.asked.insert((pending, deadline));
                inner.rpc.response(method, pending, Some(deadline)).await
            }
            Err(error) => Err(error),
        };
        // Answered, or given up on: nothing is left to wait for.
        flight.asked = None;
        let mut state = lock(&self.shared.state);
        let response = match result {
            Ok(response) => response,
            Err(error @ AcpError::Rpc { .. }) => {
                // The agent refused: nothing changed on its side.
                *state.selection_mut(kind) = previous;
                return Err(inner.explain(error));
            }
            Err(error) => {
                let failure = AcpError::SelectionInterrupted {
                    kind,
                    requested: requested.to_string(),
                    reason: error.to_string(),
                };
                *state.selection_mut(kind) = SelectionStatus::Failed(failure.clone());
                return Err(failure);
            }
        };
        if let Via::Config(_) = via {
            if let Some(options) = response
                .get("configOptions")
                .cloned()
                .and_then(|v| serde_json::from_value::<Vec<SessionConfigOption>>(v).ok())
            {
                state.config_options = options;
            }
        }
        let reported = state.catalog(kind).and_then(|(c, _)| c.current);
        // The older methods answer with nothing to check. Unless the agent
        // reported the value while it was being asked, what is known is
        // only that it accepted.
        let unconfirmable =
            !matches!(via, Via::Config(_)) && state.reports[slot(kind)] == reports_before;
        let selection = if reported.as_deref() == Some(requested) {
            SelectionStatus::Confirmed(requested.to_string())
        } else if unconfirmable {
            SelectionStatus::Accepted(requested.to_string())
        } else {
            let failure = AcpError::SelectionNotApplied {
                kind,
                requested: requested.to_string(),
                reported,
            };
            *state.selection_mut(kind) = SelectionStatus::Failed(failure.clone());
            return Err(failure);
        };
        *state.selection_mut(kind) = selection;
        Ok(())
    }

    /// Send a prompt and stream the turn. One turn runs at a time.
    ///
    /// A prompt waits for a selection in progress on the session, and is
    /// refused if a selection failed or was interrupted, or if the agent
    /// has since reported a model or mode other than the one selected
    /// ([`AcpError::SelectionNotApplied`]): a turn never runs on a choice
    /// the host did not make.
    pub async fn prompt(&self, prompt: Vec<ContentBlock>) -> Result<PromptTurn> {
        let inner = self.client.inner.clone();
        self.ensure_open()?;
        // Held until the prompt is written, so no selection is in flight
        // between the check below and the agent reading the prompt.
        let _no_selection = self.shared.selecting.lock().await;
        self.ensure_open()?;
        {
            let state = lock(&self.shared.state);
            for kind in [SelectionKind::Mode, SelectionKind::Model] {
                match &state.selection(kind) {
                    SelectionStatus::Failed(error) => return Err(error.clone()),
                    SelectionStatus::Confirmed(selected) => {
                        let reported = state.catalog(kind).and_then(|(c, _)| c.current);
                        if reported.as_deref() != Some(selected.as_str()) {
                            return Err(AcpError::SelectionNotApplied {
                                kind,
                                requested: selected.clone(),
                                reported,
                            });
                        }
                    }
                    SelectionStatus::Accepted(_) | SelectionStatus::Unset => {}
                }
            }
        }
        let events = self.shared.hold(&inner.routes)?;
        // The session's permission requests go to the host again. A close
        // that came first keeps them refused.
        inner.broker.begin_turn(&self.shared.id);
        if let Err(error) = self.ensure_open() {
            inner.broker.cancel_session(&self.shared.id);
            return Err(error);
        }
        // The prompt timeout covers sending it too: an agent that has
        // stopped reading cannot hold the call here.
        let deadline = inner
            .timeouts
            .prompt
            .map(|limit| tokio::time::Instant::now() + limit);
        let send = inner.rpc.send_request(
            "session/prompt",
            json!({"sessionId": self.shared.id, "prompt": prompt}),
        );
        let sent = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, send)
                .await
                .unwrap_or_else(|_| Err(AcpError::Timeout("session/prompt".into()))),
            None => send.await,
        };
        let pending = sent.map_err(|e| inner.explain(e))?;
        Ok(PromptTurn {
            shared: self.shared.clone(),
            inner,
            events: Some(events),
            events_open: true,
            response: Some(pending),
            outcome: None,
            deadline_at: deadline,
            deadline: deadline.map(|at| Box::pin(tokio::time::sleep_until(at))),
            cancel_deadline: None,
            timed_out: false,
            cancel_sent: false,
            cancel_write: None,
            done: false,
        })
    }

    /// Send a text prompt.
    pub async fn prompt_text(&self, text: impl Into<String>) -> Result<PromptTurn> {
        self.prompt(vec![ContentBlock::text(text)]).await
    }

    /// Cancel the running turn (`session/cancel`) and answer its pending
    /// permission requests `cancelled`. The turn ends when the agent
    /// replies, normally with [`StopReason::Cancelled`].
    ///
    /// Pending permission requests are answered at once. Sending the
    /// cancellation waits at most
    /// [`Timeouts::cancel_grace`](crate::Timeouts::cancel_grace) for the
    /// agent to take it, then fails with [`AcpError::Timeout`]; a message
    /// cut off that way closes the agent's input, as for any other request.
    ///
    /// Does nothing once the session is closed: closing it answered its
    /// permission requests, and its id may since belong to a session
    /// loaded or resumed again.
    pub async fn cancel(&self) -> Result<()> {
        cancel(&self.client.inner, &self.shared).await
    }

    /// Close the session (`session/close`, where the agent supports it).
    pub async fn close(&self) -> Result<CloseOutcome> {
        Ok(close_shared(&self.client.inner, &self.shared).await)
    }
}

async fn cancel(inner: &ClientInner, shared: &SessionShared) -> Result<()> {
    if shared.closed.load(Ordering::SeqCst) {
        return Ok(());
    }
    inner.broker.cancel_session(&shared.id);
    // An agent that has stopped reading cannot hold the caller here.
    let notify = inner
        .rpc
        .notify("session/cancel", json!({"sessionId": shared.id}));
    tokio::time::timeout(inner.timeouts.cancel_grace, notify)
        .await
        .unwrap_or_else(|_| Err(AcpError::Timeout("session/cancel".into())))
}

/// A prompt turn in progress: a stream of the agent's updates, ending when
/// the agent answers the prompt. Every update sent before the answer is
/// yielded before the stream ends.
///
/// Dropping a turn before the agent has answered it cancels it. The session
/// stays busy ([`AcpError::TurnInProgress`]) until the agent answers the
/// cancelled prompt, or the connection ends, and the rest of that turn's
/// updates are discarded, so neither the cancel nor stray updates reach the
/// next turn. That includes a turn that ended in [`AcpError::Timeout`]
/// because the agent never answered: close the session, or shut the client
/// down, to stop waiting. The wait does not keep the agent running; once
/// every client, session and turn handle is gone, the process is stopped.
pub struct PromptTurn {
    shared: Arc<SessionShared>,
    inner: Arc<ClientInner>,
    /// The session's update stream, held for the turn: `None` only once
    /// handed to the drain on drop.
    events: Option<TurnGuard>,
    events_open: bool,
    response: Option<PendingResponse>,
    outcome: Option<Result<TurnOutcome>>,
    /// When the agent must have answered by.
    deadline_at: Option<Instant>,
    deadline: Option<Pin<Box<Sleep>>>,
    cancel_deadline: Option<Pin<Box<Sleep>>>,
    timed_out: bool,
    cancel_sent: bool,
    /// A `session/cancel` sent on a deadline, while it is being written.
    cancel_write: Option<JoinHandle<()>>,
    done: bool,
}

impl std::fmt::Debug for PromptTurn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PromptTurn")
            .field("session", &self.shared.id)
            .field("done", &self.done)
            .finish_non_exhaustive()
    }
}

impl PromptTurn {
    /// The session this turn runs in.
    pub fn session_id(&self) -> &str {
        &self.shared.id
    }

    /// How the turn ended, once the stream has ended.
    pub fn outcome(&self) -> Option<&Result<TurnOutcome>> {
        self.outcome.as_ref().filter(|_| self.done)
    }

    /// Cancel the turn (see [`AcpSession::cancel`]).
    pub async fn cancel(&mut self) -> Result<()> {
        // Marked once sent: if this call is let go of first, dropping the
        // turn still cancels it.
        cancel(&self.inner, &self.shared).await?;
        self.cancel_sent = true;
        Ok(())
    }

    /// Discard the remaining updates and return how the turn ended.
    pub async fn finish(mut self) -> Result<TurnOutcome> {
        while self.next().await.is_some() {}
        self.take_outcome()
    }

    /// Collect the remaining updates and how the turn ended.
    pub async fn collect_all(mut self) -> Result<(Vec<SessionEvent>, TurnOutcome)> {
        let mut events = Vec::new();
        while let Some(event) = self.next().await {
            events.push(event);
        }
        let outcome = self.take_outcome()?;
        Ok((events, outcome))
    }

    fn take_outcome(&mut self) -> Result<TurnOutcome> {
        self.outcome.take().unwrap_or_else(|| {
            Err(AcpError::Protocol(
                "the turn ended without an outcome".into(),
            ))
        })
    }

    fn send_cancel(&mut self) {
        if self.cancel_sent || self.shared.closed.load(Ordering::SeqCst) {
            return;
        }
        self.cancel_sent = true;
        self.inner.broker.cancel_session(&self.shared.id);
        let inner = self.inner.clone();
        let id = self.shared.id.clone();
        self.cancel_write = Some(tokio::spawn(async move {
            let notify = inner.rpc.notify("session/cancel", json!({"sessionId": id}));
            let _ = tokio::time::timeout(inner.timeouts.cancel_grace, notify).await;
        }));
    }

    /// Take the answer if it has come.
    fn poll_response(&mut self, cx: &mut Context<'_>) {
        if let Some(pending) = self.response.as_mut() {
            if let Poll::Ready(received) = Pin::new(&mut pending.rx).poll(cx) {
                // Late is judged by when the answer came, not by when the
                // reader got round to it.
                if let (Ok(response), Some(deadline)) = (&received, self.deadline_at) {
                    if response.at > deadline {
                        self.timed_out = true;
                    }
                }
                self.response = None;
                self.deadline = None;
                self.cancel_deadline = None;
                self.outcome = Some(self.settle(received));
            }
        }
    }

    fn settle(
        &self,
        received: std::result::Result<Response, oneshot::error::RecvError>,
    ) -> Result<TurnOutcome> {
        match received.map(|response| response.result) {
            Ok(Ok(raw)) => {
                let stop_reason = raw
                    .get("stopReason")
                    .and_then(Value::as_str)
                    .map(|s| StopReason::from(s.to_string()))
                    .ok_or_else(|| {
                        AcpError::Protocol("session/prompt returned no stopReason".into())
                    })?;
                Ok(TurnOutcome {
                    stop_reason,
                    usage: raw.get("usage").cloned(),
                    timed_out: self.timed_out,
                    reported_model: self.shared.reported(SelectionKind::Model),
                    raw,
                })
            }
            Ok(Err(error)) => Err(self.inner.explain(AcpError::rpc("session/prompt", error))),
            Err(_) => Err(AcpError::ConnectionClosed {
                stderr: self.inner.rpc.stderr_tail(),
            }),
        }
    }
}

impl Stream for PromptTurn {
    type Item = SessionEvent;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<SessionEvent>> {
        let this = self.get_mut();
        loop {
            if this.done {
                return Poll::Ready(None);
            }
            // The answer first: a turn the agent finished in time is not
            // timed out because its reader was slow to take the updates.
            this.poll_response(cx);
            // Then deadlines, before updates, so an agent that never stops
            // sending cannot outrun them.
            if this.outcome.is_none() {
                if let Some(deadline) = this.deadline.as_mut() {
                    if deadline.as_mut().poll(cx).is_ready() {
                        this.deadline = None;
                        this.timed_out = true;
                        this.send_cancel();
                        this.cancel_deadline = Some(Box::pin(tokio::time::sleep(
                            this.inner.timeouts.cancel_grace,
                        )));
                        continue;
                    }
                }
                if let Some(deadline) = this.cancel_deadline.as_mut() {
                    if deadline.as_mut().poll(cx).is_ready() {
                        // The agent has not answered even the cancel. The
                        // turn ends now, unread updates and all; `response`
                        // is kept, so dropping the turn waits for it before
                        // the session takes another.
                        this.cancel_deadline = None;
                        this.outcome = Some(Err(AcpError::Timeout("session/prompt".into())));
                        this.done = true;
                        return Poll::Ready(None);
                    }
                }
            }
            if let (true, Some(events)) = (this.events_open, this.events.as_mut()) {
                match events.poll_recv(cx) {
                    Poll::Ready(Some(event)) => return Poll::Ready(Some(event)),
                    Poll::Ready(None) => this.events_open = false,
                    Poll::Pending => {}
                }
            }
            // Everything sent before the answer has been yielded: the
            // answer was routed after it.
            if this.outcome.is_some() {
                this.done = true;
                return Poll::Ready(None);
            }
            return Poll::Pending;
        }
    }
}

impl Drop for PromptTurn {
    fn drop(&mut self) {
        let cancel_write = self
            .cancel_write
            .take()
            .filter(|write| !write.is_finished());
        let Some(response) = self.response.take() else {
            // Answered, so every update of the turn has been routed: those
            // the caller left unread are discarded, not handed to the next
            // turn.
            if !self.done {
                if let Some(events) = self.events.as_mut() {
                    while events.try_recv().is_ok() {}
                }
            }
            // The session is free once the guard goes, or once a cancel
            // still being written has gone, so it cannot reach the next turn.
            if let (Some(write), Some(events), Ok(runtime)) = (
                cancel_write,
                self.events.take(),
                tokio::runtime::Handle::try_current(),
            ) {
                runtime.spawn(async move {
                    let _ = write.await;
                    drop(events);
                });
            }
            return;
        };
        // A closed session's turn was cancelled by the close.
        let closed = self.shared.closed.load(Ordering::SeqCst);
        if !closed {
            self.inner.broker.cancel_session(&self.shared.id);
        }
        if self.inner.rpc.is_closed() {
            return;
        }
        let (Ok(runtime), Some(events)) =
            (tokio::runtime::Handle::try_current(), self.events.take())
        else {
            return;
        };
        runtime.spawn(drain_abandoned_turn(
            self.inner.clone(),
            self.shared.id.clone(),
            !self.cancel_sent && !closed,
            cancel_write,
            events,
            response,
        ));
    }
}

/// Cancel a turn its caller let go of, and keep the session busy until the
/// agent answers it, discarding the turn's remaining updates.
async fn drain_abandoned_turn(
    inner: Arc<ClientInner>,
    session_id: String,
    send_cancel: bool,
    cancel_write: Option<JoinHandle<()>>,
    mut events: TurnGuard,
    mut response: PendingResponse,
) {
    // Sent while the session is still held, so it cannot reach a later
    // turn. Bounded: an agent that has stopped reading cannot hold it.
    if send_cancel {
        let notify = inner
            .rpc
            .notify("session/cancel", json!({"sessionId": session_id}));
        let _ = tokio::time::timeout(inner.timeouts.cancel_grace, notify).await;
    }
    // Nothing that owns the agent is kept while waiting: if every handle
    // goes, the process is stopped, the connection ends and so does this.
    drop(inner);
    loop {
        tokio::select! {
            // Answered, or the connection ended.
            _ = &mut response.rx => break,
            event = events.recv() => {
                if event.is_none() {
                    break;
                }
            }
        }
    }
    // Updates sent before the answer were routed before it resolved.
    while events.try_recv().is_ok() {}
    // A cancel sent on a deadline goes before the next turn's prompt.
    if let Some(write) = cancel_write {
        let _ = write.await;
    }
}
