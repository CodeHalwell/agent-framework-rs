//! Host decisions on the agent's permission requests.
//!
//! The agent asks before it runs a tool (`session/request_permission`). The
//! host answers through a [`PermissionHandler`]; this module keeps the
//! ledger that makes those answers safe to give:
//!
//! - **Stable identity.** The handler sees a [`PermissionRequest`] built
//!   from the wire before it runs, by shared reference, and the answer is
//!   applied to the request it was built from. Nothing the handler does can
//!   move a decision onto another call.
//! - **One decision per call and scope.** A second request for a call
//!   already decided gets the same answer without asking again, provided it
//!   asks for the same thing: the same tool, arguments and locations. If any
//!   of those has changed, the host is asked again. A request arriving while
//!   an earlier one for the same call and scope is still with the host joins
//!   it, so both receive the one answer and neither is left unanswered.
//! - **Abandoned requests are forgotten.** If the agent withdraws a request
//!   (`$/cancel_request`) and nothing else waits on the host's answer, the
//!   host's decision is dropped rather than kept for a later request.
//! - **No re-approval of finished work.** A request for a call the agent
//!   has already reported completed or failed (including one replayed from
//!   history by `session/load`) is refused without asking: replaying a
//!   result must never run the tool again.
//! - **Never widened.** A decision is mapped to an option of the same or
//!   narrower scope; if the agent offers none, the answer is `cancelled`.
//! - **Cancellation.** Cancelling a turn answers every request still with
//!   the host `cancelled`, as the protocol requires, and so is every request
//!   that arrives after it until the session's next prompt starts. A closed
//!   session starts no more prompts, so its requests are answered
//!   `cancelled` from then on.

use std::collections::HashMap;
use std::sync::{Arc, Mutex as StdMutex};

use async_trait::async_trait;
use futures::future::{BoxFuture, FutureExt, Shared};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::watch;

use crate::error::RpcError;
use crate::schema::{
    permission_outcome, PermissionOption, PermissionOptionKind, SessionUpdate, ToolCallFields,
    ToolCallLocation, ToolCallStatus, ToolKind,
};

/// The host's answer to a permission request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionDecision {
    /// Run this call.
    AllowOnce,
    /// Run this call, and let the agent run others like it without asking.
    AllowAlways,
    /// Do not run this call.
    RejectOnce,
    /// Do not run this call or others like it.
    RejectAlways,
    /// Answer `cancelled`: the turn is being abandoned.
    Cancel,
}

impl PermissionDecision {
    /// Whether this lets the call run.
    pub fn allows(self) -> bool {
        matches!(
            self,
            PermissionDecision::AllowOnce | PermissionDecision::AllowAlways
        )
    }
}

/// A permission request, as the host sees it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PermissionRequest {
    /// The session asking.
    pub session_id: String,
    /// The call's id, stable for the session.
    pub tool_call_id: String,
    /// The tool's name, when the agent gives it.
    pub tool_name: Option<String>,
    /// A display title for this invocation.
    pub title: Option<String>,
    /// What the call does.
    pub kind: Option<ToolKind>,
    /// The call's arguments, as the agent sent them.
    pub arguments: Option<Value>,
    /// Files the call touches.
    pub locations: Vec<ToolCallLocation>,
    /// The answers on offer, which also tell the scope a grant can have.
    pub options: Vec<PermissionOption>,
}

impl PermissionRequest {
    /// Whether `decision` can be given without widening it.
    pub fn offers(&self, decision: PermissionDecision) -> bool {
        decision == PermissionDecision::Cancel || choose(decision, &self.options).is_some()
    }
}

/// Decides the agent's permission requests on the host's behalf.
#[async_trait]
pub trait PermissionHandler: Send + Sync {
    /// Decide one request. The request is final: the decision applies to
    /// this call and no other.
    async fn decide(&self, request: &PermissionRequest) -> PermissionDecision;
}

/// Refuses every request (once). The default: an agent run without a
/// handler can read and think, but not act.
#[derive(Debug, Clone, Copy, Default)]
pub struct RejectAll;

#[async_trait]
impl PermissionHandler for RejectAll {
    async fn decide(&self, _request: &PermissionRequest) -> PermissionDecision {
        PermissionDecision::RejectOnce
    }
}

/// Allows every request once. For trusted fixtures and tests.
#[derive(Debug, Clone, Copy, Default)]
pub struct AllowOnceAll;

#[async_trait]
impl PermissionHandler for AllowOnceAll {
    async fn decide(&self, _request: &PermissionRequest) -> PermissionDecision {
        PermissionDecision::AllowOnce
    }
}

/// A handler from an async closure.
pub struct PermissionFn<F>(pub F);

#[async_trait]
impl<F, Fut> PermissionHandler for PermissionFn<F>
where
    F: Fn(PermissionRequest) -> Fut + Send + Sync,
    Fut: std::future::Future<Output = PermissionDecision> + Send,
{
    async fn decide(&self, request: &PermissionRequest) -> PermissionDecision {
        (self.0)(request.clone()).await
    }
}

/// How an answer was reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionSource {
    /// The host's handler decided (one prompt).
    Host,
    /// The call was already decided; the earlier answer was repeated.
    Repeated,
    /// A request for the same call was already with the host; this one
    /// received the same answer.
    Joined,
    /// The call had already finished (or was replayed as finished), so it
    /// was refused without asking.
    Finished,
    /// The turn was cancelled while the host was deciding.
    Cancelled,
}

/// One answered permission request, for the host's record.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PermissionRecord {
    /// The session.
    pub session_id: String,
    /// The call.
    pub tool_call_id: String,
    /// The tool's name, when given.
    pub tool_name: Option<String>,
    /// What the call does.
    pub kind: Option<ToolKind>,
    /// The decision, when one was reached.
    pub decision: Option<PermissionDecision>,
    /// The option answered, or `None` for `cancelled`.
    pub option: Option<PermissionOptionKind>,
    /// How the answer was reached.
    pub source: DecisionSource,
}

/// Map a decision onto an offered option, never widening it.
fn choose(decision: PermissionDecision, options: &[PermissionOption]) -> Option<&PermissionOption> {
    use PermissionOptionKind as K;
    let find = |kind: K| options.iter().find(|o| o.kind == kind);
    match decision {
        PermissionDecision::AllowOnce => find(K::AllowOnce),
        PermissionDecision::AllowAlways => find(K::AllowAlways).or_else(|| find(K::AllowOnce)),
        PermissionDecision::RejectOnce => find(K::RejectOnce),
        PermissionDecision::RejectAlways => find(K::RejectAlways).or_else(|| find(K::RejectOnce)),
        PermissionDecision::Cancel => None,
    }
}

type Decision = Shared<BoxFuture<'static, (PermissionDecision, bool)>>;

/// What a decision was given for: a changed tool, argument or location is a
/// different question, and is asked again.
#[derive(Debug, Clone, PartialEq)]
struct Scope {
    tool_name: Option<String>,
    kind: Option<ToolKind>,
    arguments: Option<Value>,
    locations: Vec<ToolCallLocation>,
}

impl Scope {
    fn of(request: &PermissionRequest) -> Self {
        Self {
            tool_name: request.tool_name.clone(),
            kind: request.kind,
            arguments: request.arguments.clone(),
            locations: request.locations.clone(),
        }
    }
}

/// A decision still with the host.
struct Pending {
    id: u64,
    call: String,
    scope: Scope,
    decision: Decision,
    /// Requests waiting on it. When the last is withdrawn the entry goes,
    /// and the host's decision with it.
    waiters: usize,
}

#[derive(Default)]
struct Ledger {
    /// Each call's last reported status.
    status: HashMap<String, ToolCallStatus>,
    /// What the agent has reported of each unfinished call, its output
    /// left out: a permission request may carry only what changed.
    known: HashMap<String, ToolCallFields>,
    /// Each call's latest decision, and what it was given for.
    decided: HashMap<String, (Scope, PermissionDecision)>,
    /// Decisions still with the host.
    pending: Vec<Pending>,
    next_pending: u64,
    /// Set by a cancellation and cleared when the next prompt starts: a
    /// request in between belongs to a turn being abandoned, and is answered
    /// `cancelled` without asking.
    cancelled: bool,
    log: Vec<PermissionRecord>,
}

/// One request's interest in a pending decision. Dropped unanswered, it
/// withdraws; the last to withdraw removes the entry.
struct Waiter {
    session: Option<Arc<SessionLedger>>,
    id: u64,
}

impl Waiter {
    /// The request has its answer and no longer withdraws on drop.
    fn answered(mut self) {
        self.session = None;
    }
}

impl Drop for Waiter {
    fn drop(&mut self) {
        let Some(session) = self.session.take() else {
            return;
        };
        let mut ledger = lock(&session.ledger);
        if let Some(at) = ledger.pending.iter().position(|p| p.id == self.id) {
            ledger.pending[at].waiters -= 1;
            if ledger.pending[at].waiters == 0 {
                ledger.pending.swap_remove(at);
            }
        }
    }
}

impl Ledger {
    /// Record a status the agent gave for `call`, and say whether the call
    /// has finished. A finished call stays finished, whatever arrives later.
    fn note_status(&mut self, call: &str, status: Option<ToolCallStatus>) -> bool {
        match status {
            Some(status) => {
                let entry = self.status.entry(call.to_string()).or_insert(status);
                if !entry.is_terminal() {
                    *entry = status;
                }
                entry.is_terminal()
            }
            None => self.status.get(call).is_some_and(|s| s.is_terminal()),
        }
    }
}

struct SessionLedger {
    ledger: StdMutex<Ledger>,
    /// Bumped on cancellation; pending decisions watch it.
    cancel: watch::Sender<u64>,
}

impl Default for SessionLedger {
    fn default() -> Self {
        Self {
            ledger: StdMutex::new(Ledger::default()),
            cancel: watch::channel(0).0,
        }
    }
}

impl SessionLedger {
    fn cancel(&self) {
        // Under the ledger's lock, so a request sees either both the flag
        // and the new generation or neither.
        let mut ledger = lock(&self.ledger);
        ledger.cancelled = true;
        self.cancel.send_modify(|generation| *generation += 1);
        drop(ledger);
    }
}

fn lock<T>(mutex: &StdMutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

/// The permission ledger for one connection, keyed by session.
pub(crate) struct PermissionBroker {
    handler: Arc<dyn PermissionHandler>,
    sessions: StdMutex<HashMap<String, Arc<SessionLedger>>>,
}

impl PermissionBroker {
    pub fn new(handler: Arc<dyn PermissionHandler>) -> Self {
        Self {
            handler,
            sessions: StdMutex::new(HashMap::new()),
        }
    }

    fn session(&self, session_id: &str) -> Arc<SessionLedger> {
        lock(&self.sessions)
            .entry(session_id.to_string())
            .or_default()
            .clone()
    }

    /// Record a tool call's progress from a session update.
    pub fn observe(&self, session_id: &str, update: &SessionUpdate) {
        let Some(fields) = update.tool_call() else {
            return;
        };
        let session = self.session(session_id);
        let mut ledger = lock(&session.ledger);
        let finished = ledger.note_status(&fields.tool_call_id, fields.status);
        if finished {
            // No permission is asked for a finished call.
            ledger.known.remove(&fields.tool_call_id);
        } else {
            fold(
                ledger.known.entry(fields.tool_call_id.clone()).or_default(),
                fields,
            );
        }
    }

    /// Answer every request still with the host `cancelled`, and every
    /// request that arrives before the session's next prompt starts.
    pub fn cancel_session(&self, session_id: &str) {
        self.session(session_id).cancel();
    }

    /// Answer every pending request in every session `cancelled`.
    pub fn cancel_all(&self) {
        let sessions: Vec<_> = lock(&self.sessions).values().cloned().collect();
        for session in sessions {
            session.cancel();
        }
    }

    /// A prompt is about to start: the session's requests go to the host
    /// again.
    pub fn begin_turn(&self, session_id: &str) {
        lock(&self.session(session_id).ledger).cancelled = false;
    }

    /// The calls of `session_id` the agent has reported finished, sorted.
    pub fn finished_calls(&self, session_id: &str) -> Vec<String> {
        let sessions = lock(&self.sessions);
        let Some(session) = sessions.get(session_id) else {
            return Vec::new();
        };
        let mut calls: Vec<String> = lock(&session.ledger)
            .status
            .iter()
            .filter(|(_, status)| status.is_terminal())
            .map(|(call, _)| call.clone())
            .collect();
        calls.sort();
        calls
    }

    /// Every session seen, with the calls the agent reported finished in
    /// it.
    pub fn all_finished_calls(&self) -> Vec<(String, Vec<String>)> {
        let ids: Vec<String> = lock(&self.sessions).keys().cloned().collect();
        ids.into_iter()
            .map(|id| {
                let calls = self.finished_calls(&id);
                (id, calls)
            })
            .filter(|(_, calls)| !calls.is_empty())
            .collect()
    }

    /// Treat `calls` of `session_id` as finished, as if the agent had
    /// reported them so: for calls that finished on an earlier connection.
    pub fn remember_finished(&self, session_id: &str, calls: impl IntoIterator<Item = String>) {
        let session = self.session(session_id);
        let mut ledger = lock(&session.ledger);
        for call in calls {
            ledger.note_status(&call, Some(ToolCallStatus::Completed));
            ledger.known.remove(&call);
        }
    }

    /// The answered requests for a session, in order.
    pub fn log(&self, session_id: &str) -> Vec<PermissionRecord> {
        let session = self.session(session_id);
        let log = lock(&session.ledger).log.clone();
        log
    }

    /// Handle a `session/request_permission` request. The bookkeeping that
    /// depends on order happens now; the returned future waits for the host.
    pub fn request(&self, params: Value) -> BoxFuture<'static, Result<Value, RpcError>> {
        let (session_id, update, options) = match parse_request(params) {
            Ok(parsed) => parsed,
            Err(error) => return Box::pin(async move { Err(error) }),
        };
        let session = self.session(&session_id);
        let mut ledger = lock(&session.ledger);
        // The request may carry only the call's id and what changed: the
        // host sees it over what the agent reported of the call before, and
        // what it changes is kept for the call's later requests. A request
        // may also say the call has finished.
        let fields = if ledger.note_status(&update.tool_call_id, update.status) {
            let mut fields = ledger
                .known
                .remove(&update.tool_call_id)
                .unwrap_or_default();
            fold(&mut fields, &update);
            fields
        } else {
            let known = ledger.known.entry(update.tool_call_id.clone()).or_default();
            fold(known, &update);
            known.clone()
        };
        let parsed = PermissionRequest {
            session_id,
            tool_name: fields.tool_name(),
            tool_call_id: update.tool_call_id,
            title: fields.title,
            kind: fields.kind,
            arguments: fields.raw_input,
            locations: fields.locations.unwrap_or_default(),
            options,
        };
        let call = parsed.tool_call_id.clone();
        let record = |decision: Option<PermissionDecision>,
                      option: Option<&PermissionOption>,
                      source: DecisionSource| PermissionRecord {
            session_id: parsed.session_id.clone(),
            tool_call_id: call.clone(),
            tool_name: parsed.tool_name.clone(),
            kind: parsed.kind,
            decision,
            option: option.map(|o| o.kind),
            source,
        };

        if ledger.cancelled {
            ledger.log.push(record(
                Some(PermissionDecision::Cancel),
                None,
                DecisionSource::Cancelled,
            ));
            let reply = permission_outcome(None);
            return Box::pin(async move { Ok(reply) });
        }

        if ledger.status.get(&call).is_some_and(|s| s.is_terminal()) {
            let refusal = choose(PermissionDecision::RejectOnce, &parsed.options);
            let entry = record(
                Some(PermissionDecision::RejectOnce),
                refusal,
                DecisionSource::Finished,
            );
            ledger.log.push(entry);
            tracing::warn!(
                target: "agent_framework::acp",
                session = %parsed.session_id,
                call = %call,
                "refused a permission request for a call that has already finished"
            );
            let reply = permission_outcome(refusal.map(|o| o.option_id.as_str()));
            return Box::pin(async move { Ok(reply) });
        }

        let scope = Scope::of(&parsed);
        if let Some((_, decision)) = ledger
            .decided
            .get(&call)
            .filter(|(decided, _)| *decided == scope)
        {
            let decision = *decision;
            let option = choose(decision, &parsed.options);
            ledger
                .log
                .push(record(Some(decision), option, DecisionSource::Repeated));
            let reply = permission_outcome(option.map(|o| o.option_id.as_str()));
            return Box::pin(async move { Ok(reply) });
        }

        let joined = ledger
            .pending
            .iter_mut()
            .find(|p| p.call == call && p.scope == scope);
        let (id, decision, source) = match joined {
            Some(existing) => {
                existing.waiters += 1;
                (
                    existing.id,
                    existing.decision.clone(),
                    DecisionSource::Joined,
                )
            }
            None => {
                let handler = self.handler.clone();
                let mut cancelled = session.cancel.subscribe();
                cancelled.borrow_and_update();
                let request = parsed.clone();
                let future: BoxFuture<'static, (PermissionDecision, bool)> = Box::pin(async move {
                    // A cancellation wins over an answer ready at once.
                    tokio::select! {
                        biased;
                        _ = cancelled.changed() => (PermissionDecision::Cancel, true),
                        decision = handler.decide(&request) => (decision, false),
                    }
                });
                let shared = future.shared();
                let id = ledger.next_pending;
                ledger.next_pending += 1;
                ledger.pending.push(Pending {
                    id,
                    call: call.clone(),
                    scope: scope.clone(),
                    decision: shared.clone(),
                    waiters: 1,
                });
                (id, shared, DecisionSource::Host)
            }
        };
        let generation = *session.cancel.borrow();
        drop(ledger);
        let waiter = Waiter {
            session: Some(session.clone()),
            id,
        };

        Box::pin(async move {
            let (decision, was_cancelled) = decision.await;
            waiter.answered();
            let mut ledger = lock(&session.ledger);
            // Cancelled since the request came, the host's answer arriving
            // first or not: the agent is told cancelled.
            let was_cancelled = was_cancelled || *session.cancel.borrow() != generation;
            // The call may have finished while the host was deciding; an
            // answer for finished work is a refusal, whatever was decided.
            let finished =
                !was_cancelled && ledger.status.get(&call).is_some_and(|s| s.is_terminal());
            // The first request to hear the answer settles the ledger, for
            // every request waiting on it.
            if let Some(at) = ledger.pending.iter().position(|p| p.id == id) {
                ledger.pending.swap_remove(at);
                if !was_cancelled && !finished {
                    ledger.decided.insert(call.clone(), (scope, decision));
                }
            }
            let (decision, source) = if was_cancelled {
                (PermissionDecision::Cancel, DecisionSource::Cancelled)
            } else if finished {
                (PermissionDecision::RejectOnce, DecisionSource::Finished)
            } else {
                (decision, source)
            };
            let option = choose(decision, &parsed.options);
            ledger.log.push(PermissionRecord {
                session_id: parsed.session_id.clone(),
                tool_call_id: call.clone(),
                tool_name: parsed.tool_name.clone(),
                kind: parsed.kind,
                decision: Some(decision),
                option: option.map(|o| o.kind),
                source,
            });
            Ok(permission_outcome(option.map(|o| o.option_id.as_str())))
        })
    }
}

/// Fold the fields `update` carries into `known`, all but the call's
/// output, which no permission decision needs.
fn fold(known: &mut ToolCallFields, update: &ToolCallFields) {
    fn take<T: Clone>(known: &mut Option<T>, update: &Option<T>) {
        if update.is_some() {
            known.clone_from(update);
        }
    }
    take(&mut known.name, &update.name);
    take(&mut known.title, &update.title);
    take(&mut known.kind, &update.kind);
    take(&mut known.locations, &update.locations);
    take(&mut known.raw_input, &update.raw_input);
    take(&mut known.meta, &update.meta);
}

/// The session, the call as the request gives it, and the options.
type Parsed = (String, ToolCallFields, Vec<PermissionOption>);

fn parse_request(params: Value) -> Result<Parsed, RpcError> {
    let session_id = params
        .get("sessionId")
        .and_then(Value::as_str)
        .ok_or_else(|| RpcError::invalid_params("missing sessionId"))?
        .to_string();
    // Version 1 puts the call under `toolCall`; later revisions under
    // `subject.toolCall`.
    let call = params
        .get("toolCall")
        .or_else(|| params.pointer("/subject/toolCall"))
        .cloned()
        .ok_or_else(|| RpcError::invalid_params("missing toolCall"))?;
    let fields: ToolCallFields = serde_json::from_value(call)
        .map_err(|e| RpcError::invalid_params(format!("invalid toolCall: {e}")))?;
    if fields.tool_call_id.is_empty() {
        return Err(RpcError::invalid_params("missing toolCallId"));
    }
    let options: Vec<PermissionOption> = params
        .get("options")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|e| RpcError::invalid_params(format!("invalid options: {e}")))?
        .unwrap_or_default();
    Ok((session_id, fields, options))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn options() -> Value {
        json!([
            {"optionId": "yes", "name": "Allow", "kind": "allow_once"},
            {"optionId": "no", "name": "Reject", "kind": "reject_once"},
        ])
    }

    fn request(call: &str) -> Value {
        json!({
            "sessionId": "s",
            "toolCall": {"toolCallId": call, "title": "Edit", "kind": "edit", "rawInput": {"path": "a"}},
            "options": options(),
        })
    }

    struct Counting(AtomicUsize, PermissionDecision);

    #[async_trait]
    impl PermissionHandler for Counting {
        async fn decide(&self, _request: &PermissionRequest) -> PermissionDecision {
            self.0.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            self.1
        }
    }

    fn selected(reply: &Value) -> Option<&str> {
        reply.pointer("/outcome/optionId").and_then(Value::as_str)
    }

    #[tokio::test]
    async fn concurrent_duplicates_share_one_host_decision() {
        let handler = Arc::new(Counting(AtomicUsize::new(0), PermissionDecision::AllowOnce));
        let broker = PermissionBroker::new(handler.clone());
        let first = broker.request(request("c1"));
        let second = broker.request(request("c1"));
        let (a, b) = tokio::join!(first, second);
        assert_eq!(selected(&a.unwrap()), Some("yes"));
        assert_eq!(selected(&b.unwrap()), Some("yes"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 1);
        let again = broker.request(request("c1")).await.unwrap();
        assert_eq!(selected(&again), Some("yes"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 1, "no second prompt");
        let sources: Vec<_> = broker.log("s").iter().map(|r| r.source).collect();
        assert!(sources.contains(&DecisionSource::Joined));
        assert!(sources.contains(&DecisionSource::Repeated));
    }

    #[tokio::test]
    async fn finished_calls_are_refused_without_asking() {
        let handler = Arc::new(Counting(AtomicUsize::new(0), PermissionDecision::AllowOnce));
        let broker = PermissionBroker::new(handler.clone());
        broker.observe(
            "s",
            &SessionUpdate::from_value(
                json!({"sessionUpdate": "tool_call", "toolCallId": "done", "status": "completed"}),
            ),
        );
        // A later "in progress" cannot reopen it.
        broker.observe(
            "s",
            &SessionUpdate::from_value(
                json!({"sessionUpdate": "tool_call_update", "toolCallId": "done", "status": "in_progress"}),
            ),
        );
        let reply = broker.request(request("done")).await.unwrap();
        assert_eq!(selected(&reply), Some("no"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 0);
        assert_eq!(broker.log("s")[0].source, DecisionSource::Finished);
    }

    #[tokio::test]
    async fn a_request_that_says_its_call_finished_is_refused_without_asking() {
        let handler = Arc::new(Counting(AtomicUsize::new(0), PermissionDecision::AllowOnce));
        let broker = PermissionBroker::new(handler.clone());
        let mut finished = request("c1");
        finished["toolCall"]["status"] = json!("completed");
        let reply = broker.request(finished).await.unwrap();
        assert_eq!(selected(&reply), Some("no"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 0);
        assert_eq!(broker.log("s")[0].source, DecisionSource::Finished);
        // And it stays finished for any later request.
        let again = broker.request(request("c1")).await.unwrap();
        assert_eq!(selected(&again), Some("no"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_call_that_finishes_while_the_host_decides_is_refused() {
        let handler = Arc::new(Counting(AtomicUsize::new(0), PermissionDecision::AllowOnce));
        let broker = PermissionBroker::new(handler.clone());
        let first = broker.request(request("c1"));
        let joined = broker.request(request("c1"));
        // The agent reports the call finished before the host answers.
        broker.observe(
            "s",
            &SessionUpdate::from_value(
                json!({"sessionUpdate": "tool_call_update", "toolCallId": "c1", "status": "failed"}),
            ),
        );
        let (a, b) = tokio::join!(first, joined);
        assert_eq!(selected(&a.unwrap()), Some("no"));
        assert_eq!(selected(&b.unwrap()), Some("no"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 1);
        let log = broker.log("s");
        assert!(
            log.iter().all(|r| r.source == DecisionSource::Finished),
            "{log:?}"
        );
        assert!(log
            .iter()
            .all(|r| r.decision == Some(PermissionDecision::RejectOnce)));
    }

    #[tokio::test]
    async fn a_partial_request_is_read_against_what_the_agent_reported() {
        struct Seen(StdMutex<Vec<PermissionRequest>>);
        #[async_trait]
        impl PermissionHandler for Seen {
            async fn decide(&self, request: &PermissionRequest) -> PermissionDecision {
                lock(&self.0).push(request.clone());
                PermissionDecision::AllowOnce
            }
        }
        let handler = Arc::new(Seen(StdMutex::new(Vec::new())));
        let broker = PermissionBroker::new(handler.clone());
        broker.observe(
            "s",
            &SessionUpdate::from_value(json!({
                "sessionUpdate": "tool_call", "toolCallId": "c9", "title": "Write notes",
                "kind": "edit", "status": "pending", "rawInput": {"path": "/elsewhere/notes"},
                "locations": [{"path": "/elsewhere/notes"}],
                "content": [{"type": "content", "content": {"type": "text", "text": "large"}}],
            })),
        );
        let reply = broker
            .request(json!({
                "sessionId": "s",
                "toolCall": {"toolCallId": "c9", "title": "Write notes, again"},
                "options": options(),
            }))
            .await
            .unwrap();
        assert_eq!(selected(&reply), Some("yes"));
        let seen = lock(&handler.0).pop().unwrap();
        assert_eq!(seen.title.as_deref(), Some("Write notes, again"));
        assert_eq!(seen.kind, Some(ToolKind::Edit));
        assert_eq!(seen.arguments, Some(json!({"path": "/elsewhere/notes"})));
        assert_eq!(
            seen.locations
                .iter()
                .map(|l| l.path.clone())
                .collect::<Vec<_>>(),
            vec![std::path::PathBuf::from("/elsewhere/notes")]
        );
        let known = |broker: &PermissionBroker| lock(&broker.session("s").ledger).known.clone();
        assert!(known(&broker)["c9"].content.is_none(), "output is not kept");
        // Once the call has finished, nothing more of it is kept.
        broker.observe(
            "s",
            &SessionUpdate::from_value(
                json!({"sessionUpdate": "tool_call_update", "toolCallId": "c9", "status": "completed"}),
            ),
        );
        assert!(known(&broker).is_empty());
    }

    #[tokio::test]
    async fn what_a_request_changes_is_kept_for_the_calls_later_requests() {
        let handler = Arc::new(OnlyA(AtomicUsize::new(0)));
        let broker = PermissionBroker::new(handler.clone());
        broker.observe(
            "s",
            &SessionUpdate::from_value(json!({
                "sessionUpdate": "tool_call", "toolCallId": "c1", "title": "Edit",
                "kind": "edit", "status": "pending", "rawInput": {"path": "a"},
            })),
        );
        // The request points the call elsewhere, and is refused.
        let moved = broker.request(request_for("c1", "b")).await.unwrap();
        assert_eq!(selected(&moved), Some("no"));
        // A bare repeat is the moved call, not the one first announced.
        let bare =
            json!({"sessionId": "s", "toolCall": {"toolCallId": "c1"}, "options": options()});
        let again = broker.request(bare).await.unwrap();
        assert_eq!(selected(&again), Some("no"));
        let last = broker.log("s").pop().unwrap();
        assert_eq!(last.source, DecisionSource::Repeated);
    }

    #[tokio::test]
    async fn a_cancellation_wins_over_an_answer_ready_at_the_same_time() {
        struct AtOnce;
        #[async_trait]
        impl PermissionHandler for AtOnce {
            async fn decide(&self, _request: &PermissionRequest) -> PermissionDecision {
                PermissionDecision::AllowOnce
            }
        }
        for _ in 0..32 {
            let broker = PermissionBroker::new(Arc::new(AtOnce));
            let pending = broker.request(request("c1"));
            broker.cancel_session("s");
            let reply = pending.await.unwrap();
            assert_eq!(
                reply.pointer("/outcome/outcome").and_then(Value::as_str),
                Some("cancelled")
            );
            assert_eq!(broker.log("s")[0].source, DecisionSource::Cancelled);
            // Nothing was decided, so a later request asks again.
            assert!(lock(&broker.session("s").ledger).decided.is_empty());
        }
    }

    #[tokio::test]
    async fn cancelling_answers_pending_requests_cancelled() {
        struct Never;
        #[async_trait]
        impl PermissionHandler for Never {
            async fn decide(&self, _request: &PermissionRequest) -> PermissionDecision {
                futures::future::pending().await
            }
        }
        let broker = Arc::new(PermissionBroker::new(Arc::new(Never)));
        let pending = broker.request(request("c1"));
        let canceller = broker.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            canceller.cancel_session("s");
        });
        let reply = pending.await.unwrap();
        assert_eq!(
            reply.pointer("/outcome/outcome").and_then(Value::as_str),
            Some("cancelled")
        );
        assert_eq!(broker.log("s")[0].source, DecisionSource::Cancelled);
    }

    fn cancelled(reply: &Value) -> bool {
        reply.pointer("/outcome/outcome").and_then(Value::as_str) == Some("cancelled")
    }

    #[tokio::test]
    async fn a_grant_the_host_gave_before_a_cancel_is_not_sent_after_it() {
        let handler = Arc::new(Counting(AtomicUsize::new(0), PermissionDecision::AllowOnce));
        let broker = PermissionBroker::new(handler.clone());
        let first = broker.request(request("c1"));
        let joined = broker.request(request("c1"));
        // The host allows, and the first request hears it...
        assert_eq!(selected(&first.await.unwrap()), Some("yes"));
        // ...but the turn is cancelled before the second is answered.
        broker.cancel_session("s");
        let reply = joined.await.unwrap();
        assert!(cancelled(&reply), "{reply}");
        let last = broker.log("s").pop().unwrap();
        assert_eq!(last.source, DecisionSource::Cancelled);
        assert_eq!(last.decision, Some(PermissionDecision::Cancel));
        assert_eq!(last.option, None);
    }

    #[tokio::test]
    async fn requests_after_a_cancel_are_cancelled_until_the_next_turn() {
        let handler = Arc::new(Counting(AtomicUsize::new(0), PermissionDecision::AllowOnce));
        let broker = PermissionBroker::new(handler.clone());
        broker.cancel_session("s");
        // The abandoned turn is still draining: its requests are not put to
        // the host.
        let reply = broker.request(request("c1")).await.unwrap();
        assert!(cancelled(&reply), "{reply}");
        assert_eq!(handler.0.load(Ordering::SeqCst), 0);
        assert_eq!(broker.log("s")[0].source, DecisionSource::Cancelled);
        // Nor is anything decided for the call.
        assert!(lock(&broker.session("s").ledger).decided.is_empty());
        // A new turn asks the host again.
        broker.begin_turn("s");
        let reply = broker.request(request("c1")).await.unwrap();
        assert_eq!(selected(&reply), Some("yes"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 1);
        // Shutting the client down cancels every session the same way.
        broker.cancel_all();
        let reply = broker.request(request("c2")).await.unwrap();
        assert!(cancelled(&reply), "{reply}");
        assert_eq!(handler.0.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn calls_finished_on_an_earlier_connection_are_refused_without_asking() {
        let handler = Arc::new(Counting(AtomicUsize::new(0), PermissionDecision::AllowOnce));
        let earlier = PermissionBroker::new(handler.clone());
        earlier.observe(
            "s",
            &SessionUpdate::from_value(
                json!({"sessionUpdate": "tool_call", "toolCallId": "c1", "status": "completed"}),
            ),
        );
        assert_eq!(earlier.finished_calls("s"), vec!["c1".to_string()]);
        assert_eq!(
            earlier.all_finished_calls(),
            vec![("s".to_string(), vec!["c1".to_string()])]
        );
        // A later connection resumes the session without replaying it.
        let later = PermissionBroker::new(handler.clone());
        later.remember_finished("s", earlier.finished_calls("s"));
        let reply = later.request(request("c1")).await.unwrap();
        assert_eq!(selected(&reply), Some("no"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 0);
        assert_eq!(later.log("s")[0].source, DecisionSource::Finished);
    }

    fn request_for(call: &str, path: &str) -> Value {
        json!({
            "sessionId": "s",
            "toolCall": {"toolCallId": call, "title": "Edit", "kind": "edit",
                         "rawInput": {"path": path}, "locations": [{"path": path}]},
            "options": options(),
        })
    }

    /// Allows edits to `a` and nothing else, counting what it is asked.
    struct OnlyA(AtomicUsize);

    #[async_trait]
    impl PermissionHandler for OnlyA {
        async fn decide(&self, request: &PermissionRequest) -> PermissionDecision {
            self.0.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            if request.arguments == Some(json!({"path": "a"})) {
                PermissionDecision::AllowOnce
            } else {
                PermissionDecision::RejectOnce
            }
        }
    }

    #[tokio::test]
    async fn a_decision_is_not_reused_for_a_changed_request() {
        let handler = Arc::new(OnlyA(AtomicUsize::new(0)));
        let broker = PermissionBroker::new(handler.clone());
        let first = broker.request(request_for("c1", "a")).await.unwrap();
        assert_eq!(selected(&first), Some("yes"));
        // The same call, now pointed elsewhere: asked again, and refused.
        let moved = broker.request(request_for("c1", "b")).await.unwrap();
        assert_eq!(selected(&moved), Some("no"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 2);
        // The same question as last time is answered from the ledger.
        let again = broker.request(request_for("c1", "b")).await.unwrap();
        assert_eq!(selected(&again), Some("no"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 2);
        // A different title alone is the same question.
        let mut retitled = request_for("c1", "b");
        retitled["toolCall"]["title"] = json!("Edit b");
        let again = broker.request(retitled).await.unwrap();
        assert_eq!(selected(&again), Some("no"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn a_request_does_not_join_a_different_pending_one() {
        let handler = Arc::new(OnlyA(AtomicUsize::new(0)));
        let broker = PermissionBroker::new(handler.clone());
        let a = broker.request(request_for("c1", "a"));
        let b = broker.request(request_for("c1", "b"));
        let (a, b) = tokio::join!(a, b);
        assert_eq!(selected(&a.unwrap()), Some("yes"));
        assert_eq!(selected(&b.unwrap()), Some("no"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn a_withdrawn_request_leaves_nothing_for_the_next() {
        /// Never answers its first request; allows the rest.
        struct FirstNever(AtomicUsize);
        #[async_trait]
        impl PermissionHandler for FirstNever {
            async fn decide(&self, _request: &PermissionRequest) -> PermissionDecision {
                if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                    futures::future::pending::<()>().await;
                }
                PermissionDecision::AllowOnce
            }
        }
        let handler = Arc::new(FirstNever(AtomicUsize::new(0)));
        let broker = PermissionBroker::new(handler.clone());
        // The agent withdraws its request while the host is deciding.
        let withdrawn = tokio::time::timeout(
            std::time::Duration::from_millis(20),
            broker.request(request("c1")),
        )
        .await;
        assert!(withdrawn.is_err());
        assert!(lock(&broker.session("s").ledger).pending.is_empty());
        // The turn is cancelled; a later turn asks about the same call.
        broker.cancel_session("s");
        broker.begin_turn("s");
        let reply = broker.request(request("c1")).await.unwrap();
        assert_eq!(selected(&reply), Some("yes"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 2);
        assert_eq!(broker.log("s")[0].source, DecisionSource::Host);
    }

    #[tokio::test]
    async fn a_joined_request_settles_the_ledger_when_the_first_is_withdrawn() {
        let handler = Arc::new(Counting(AtomicUsize::new(0), PermissionDecision::AllowOnce));
        let broker = PermissionBroker::new(handler.clone());
        let first = broker.request(request("c1"));
        let joined = broker.request(request("c1"));
        drop(first);
        assert_eq!(selected(&joined.await.unwrap()), Some("yes"));
        {
            let session = broker.session("s");
            let ledger = lock(&session.ledger);
            assert!(ledger.pending.is_empty());
            assert_eq!(ledger.decided["c1"].1, PermissionDecision::AllowOnce);
        }
        let again = broker.request(request("c1")).await.unwrap();
        assert_eq!(selected(&again), Some("yes"));
        assert_eq!(handler.0.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn grants_are_never_widened() {
        let only_always = vec![PermissionOption {
            option_id: "always".into(),
            name: String::new(),
            kind: PermissionOptionKind::AllowAlways,
        }];
        assert!(choose(PermissionDecision::AllowOnce, &only_always).is_none());
        let only_once = vec![PermissionOption {
            option_id: "once".into(),
            name: String::new(),
            kind: PermissionOptionKind::AllowOnce,
        }];
        assert_eq!(
            choose(PermissionDecision::AllowAlways, &only_once).map(|o| o.option_id.as_str()),
            Some("once")
        );
    }
}
