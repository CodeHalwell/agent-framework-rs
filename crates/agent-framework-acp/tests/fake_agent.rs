//! The session contract, end to end, against `af-acp-fake-agent`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use agent_framework_acp::schema::{SessionUpdate, StopReason, ToolCallStatus};
use agent_framework_acp::{
    AcpAgent, AcpClient, AcpError, AgentCommand, CloseOutcome, DecisionSource, PermissionDecision,
    PermissionHandler, PermissionRequest, SelectionKind, SelectionStatus, SessionConfig,
    SessionEvent, ShutdownPolicy, Timeouts,
};
use agent_framework_core::agent::SupportsAgentRun;
use agent_framework_core::types::Message;
use async_trait::async_trait;
use futures::StreamExt;

fn fake(scenarios: &[&str]) -> AgentCommand {
    let mut command = AgentCommand::new(env!("CARGO_BIN_EXE_af-acp-fake-agent"));
    for scenario in scenarios {
        command = command.args(["--scenario", scenario]);
    }
    command
}

fn workspace(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("af-acp-{name}-{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn quick() -> Timeouts {
    Timeouts {
        initialize: Duration::from_secs(20),
        request: Duration::from_secs(20),
        drain: Duration::from_secs(2),
        shutdown: ShutdownPolicy {
            exit_grace: Duration::from_secs(2),
            term_grace: Duration::from_millis(500),
        },
        ..Timeouts::default()
    }
}

/// Answers with a fixed decision and counts the prompts the host saw.
struct Host {
    decision: PermissionDecision,
    prompts: AtomicUsize,
}

impl Host {
    fn new(decision: PermissionDecision) -> Arc<Self> {
        Arc::new(Self {
            decision,
            prompts: AtomicUsize::new(0),
        })
    }

    fn prompts(&self) -> usize {
        self.prompts.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl PermissionHandler for Host {
    async fn decide(&self, request: &PermissionRequest) -> PermissionDecision {
        assert!(!request.tool_call_id.is_empty());
        self.prompts.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(10)).await;
        self.decision
    }
}

async fn connect(scenarios: &[&str], host: Arc<dyn PermissionHandler>) -> AcpClient {
    AcpClient::builder(fake(scenarios))
        .permission_handler(host)
        .timeouts(quick())
        .connect()
        .await
        .expect("the fake agent starts")
}

fn text_of(events: &[SessionEvent]) -> String {
    events
        .iter()
        .filter_map(|e| match &e.update {
            SessionUpdate::AgentMessageChunk { content, .. } => content.as_text(),
            _ => None,
        })
        .collect()
}

fn notes(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("notes.txt")).unwrap_or_default()
}

#[tokio::test]
async fn a_turn_streams_in_order_and_an_allowed_edit_lands() {
    let dir = workspace("stream");
    let host = Host::new(PermissionDecision::AllowOnce);
    let client = connect(&[], host.clone()).await;
    assert_eq!(client.agent_info().unwrap().name, "af-acp-fake-agent");
    let session = client
        .new_session(SessionConfig::new(&dir).model("fake-deep").mode("code"))
        .await
        .unwrap();
    assert_eq!(session.selected_model().as_deref(), Some("fake-deep"));
    assert_eq!(session.modes().unwrap().current.as_deref(), Some("code"));
    assert_eq!(session.models().unwrap().ids(), ["fake-fast", "fake-deep"]);

    let (events, outcome) = session
        .prompt_text("add a line")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    let kinds: Vec<&str> = events
        .iter()
        .map(|e| match &e.update {
            SessionUpdate::AgentThoughtChunk { .. } => "thought",
            SessionUpdate::AgentMessageChunk { .. } => "message",
            SessionUpdate::ToolCall(_) => "tool_call",
            SessionUpdate::ToolCallUpdate(_) => "tool_call_update",
            _ => "other",
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "thought",
            "message",
            "tool_call",
            "tool_call_update",
            "message"
        ]
    );
    assert!(events.iter().all(|e| !e.replayed));
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert_eq!(outcome.reported_model.as_deref(), Some("fake-deep"));
    assert!(text_of(&events).contains("[fake-deep] Working on: add a line"));
    assert_eq!(notes(&dir), "add a line\n");
    assert_eq!(host.prompts(), 1);
    let log = session.permission_log();
    assert_eq!(log.len(), 1);
    assert_eq!(log[0].source, DecisionSource::Host);
    assert_eq!(log[0].tool_name.as_deref(), Some("write_file"));

    let report = client.shutdown().await;
    assert_eq!(
        report.sessions,
        [(session.id().to_string(), CloseOutcome::Acknowledged)]
    );
    assert!(report.drained);
    assert!(report.process.exited_within_grace);
    assert!(report.is_clean(), "{report:?}");
}

#[tokio::test]
async fn a_denial_is_honoured() {
    let dir = workspace("deny");
    let client = connect(&[], Host::new(PermissionDecision::RejectOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let (events, outcome) = session
        .prompt_text("do not write")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    let failed = events.iter().any(|e| {
        matches!(&e.update, SessionUpdate::ToolCallUpdate(f) if f.status == Some(ToolCallStatus::Failed))
    });
    assert!(failed);
    assert!(!dir.join("notes.txt").exists());
    assert_eq!(
        session.permission_log()[0].option,
        Some(agent_framework_acp::schema::PermissionOptionKind::RejectOnce)
    );
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn the_default_handler_refuses() {
    let dir = workspace("default");
    let client = AcpClient::builder(fake(&[]))
        .timeouts(quick())
        .connect()
        .await
        .unwrap();
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    session
        .prompt_text("x")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert!(!dir.join("notes.txt").exists());
    client.shutdown().await;
}

#[tokio::test]
async fn a_model_not_on_offer_is_refused_without_substitution() {
    let dir = workspace("unsupported");
    let client = connect(&[], Host::new(PermissionDecision::AllowOnce)).await;
    let error = client
        .new_session(SessionConfig::new(&dir).model("fake"))
        .await
        .unwrap_err();
    match error {
        AcpError::UnsupportedSelection {
            kind,
            requested,
            available,
        } => {
            assert_eq!(kind, SelectionKind::Model);
            assert_eq!(requested, "fake");
            assert_eq!(available, ["fake-fast", "fake-deep"]);
        }
        other => panic!("{other:?}"),
    }
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn an_interrupted_model_selection_blocks_prompts_and_cleans_up() {
    let dir = workspace("interrupted");
    let client = connect(&["model-exit"], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let error = session.select_model("fake-deep").await.unwrap_err();
    assert!(
        matches!(
            error,
            AcpError::SelectionInterrupted {
                kind: SelectionKind::Model,
                ..
            }
        ),
        "{error:?}"
    );
    let refused = session.prompt_text("run anyway").await.unwrap_err();
    assert!(
        matches!(refused, AcpError::SelectionInterrupted { .. }),
        "{refused:?}"
    );
    let report = client.shutdown().await;
    assert!(report.is_clean(), "{report:?}");
    assert!(report.process.exit_status.is_some());
}

#[tokio::test]
async fn an_interrupted_selection_during_setup_fails_the_session() {
    let dir = workspace("interrupted-setup");
    let client = connect(&["model-exit"], Host::new(PermissionDecision::AllowOnce)).await;
    let error = client
        .new_session(SessionConfig::new(&dir).model("fake-deep"))
        .await
        .unwrap_err();
    assert!(
        matches!(error, AcpError::SelectionInterrupted { .. }),
        "{error:?}"
    );
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_selection_the_agent_ignores_is_detected() {
    let dir = workspace("ignored");
    let client = connect(&["model-ignored"], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    match session.select_model("fake-deep").await.unwrap_err() {
        AcpError::SelectionNotApplied {
            requested,
            reported,
            ..
        } => {
            assert_eq!(requested, "fake-deep");
            assert_eq!(reported.as_deref(), Some("fake-fast"));
        }
        other => panic!("{other:?}"),
    }
    assert!(session.prompt_text("x").await.is_err());
    // A selection that succeeds clears the block.
    session.select_model("fake-fast").await.unwrap();
    session
        .prompt_text("x")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    client.shutdown().await;
}

#[tokio::test]
async fn legacy_model_fields_are_selected_through_set_model() {
    let dir = workspace("legacy");
    let client = connect(&["legacy-models"], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client
        .new_session(SessionConfig::new(&dir).model("fake-deep").mode("code"))
        .await
        .unwrap();
    // The older methods answer with nothing to check: the selection is
    // accepted, not confirmed, and the agent's report is left as it was.
    assert_eq!(session.reported_model().as_deref(), Some("fake-fast"));
    assert_eq!(session.selected_model(), None);
    assert!(
        matches!(session.selection(SelectionKind::Model), SelectionStatus::Accepted(m) if m == "fake-deep")
    );
    let (events, _) = session
        .prompt_text("hi")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert!(text_of(&events).contains("[fake-deep]"));
    client.shutdown().await;
}

#[tokio::test]
async fn missing_sign_in_is_reported_with_the_agents_methods() {
    let dir = workspace("auth");
    let client = connect(&["auth-required"], Host::new(PermissionDecision::AllowOnce)).await;
    match client
        .new_session(SessionConfig::new(&dir))
        .await
        .unwrap_err()
    {
        AcpError::AuthenticationRequired { methods, .. } => {
            assert_eq!(methods[0].id, "fake-login");
        }
        other => panic!("{other:?}"),
    }
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn replayed_and_completed_calls_are_never_approved_or_run_again() {
    let dir = workspace("replay");
    let host = Host::new(PermissionDecision::AllowOnce);
    let client = connect(&["replay-bug"], host.clone()).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    session
        .prompt_text("one")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(host.prompts(), 1);

    // The agent re-asks for the call that already ran, then asks for its
    // new call twice at once.
    let (events, outcome) = session
        .prompt_text("two")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert!(
        text_of(&events).contains(": reject]"),
        "{}",
        text_of(&events)
    );
    assert_eq!(
        host.prompts(),
        2,
        "one prompt per new call, none for the rerun"
    );
    assert_eq!(
        notes(&dir),
        "one\ntwo\n",
        "the first edit did not run again"
    );
    let sources: Vec<DecisionSource> = session.permission_log().iter().map(|r| r.source).collect();
    assert!(sources.contains(&DecisionSource::Finished), "{sources:?}");
    assert!(sources.contains(&DecisionSource::Joined), "{sources:?}");
    let id = session.id().to_string();
    assert!(client.shutdown().await.is_clean());

    // Across a restart: load replays history, including a completed call.
    let client = connect(&["replay-bug"], host.clone()).await;
    let (session, replayed) = client
        .load_session(&id, SessionConfig::new(&dir))
        .await
        .unwrap();
    assert!(!replayed.is_empty());
    assert!(replayed.iter().all(|e| e.replayed));
    assert!(replayed.iter().any(|e| matches!(
        &e.update,
        SessionUpdate::ToolCall(f) if f.tool_call_id == "call-replayed"
    )));
    let (events, _) = session
        .prompt_text("three")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert!(text_of(&events).contains("[re-asked call-replayed: reject]"));
    assert_eq!(host.prompts(), 3, "only the new call reached the host");
    assert_eq!(notes(&dir), "one\ntwo\nthree\n");
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn cancelling_answers_a_pending_approval_and_ends_the_turn() {
    struct Undecided;
    #[async_trait]
    impl PermissionHandler for Undecided {
        async fn decide(&self, _request: &PermissionRequest) -> PermissionDecision {
            futures::future::pending().await
        }
    }
    let dir = workspace("cancel");
    let client = connect(&[], Arc::new(Undecided)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let mut turn = session.prompt_text("wait").await.unwrap();
    while let Some(event) = turn.next().await {
        if matches!(event.update, SessionUpdate::ToolCall(_)) {
            break;
        }
    }
    // Give the permission request time to reach the host.
    tokio::time::sleep(Duration::from_millis(100)).await;
    turn.cancel().await.unwrap();
    let outcome = turn.finish().await.unwrap();
    assert_eq!(outcome.stop_reason, StopReason::Cancelled);
    let log = session.permission_log();
    assert_eq!(log.len(), 1);
    assert_eq!(log[0].source, DecisionSource::Cancelled);
    assert!(!dir.join("notes.txt").exists());
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_turn_past_its_timeout_is_cancelled() {
    let dir = workspace("timeout");
    let client = AcpClient::builder(fake(&["slow"]))
        .timeouts(Timeouts {
            prompt: Some(Duration::from_millis(200)),
            ..quick()
        })
        .connect()
        .await
        .unwrap();
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let outcome = session
        .prompt_text("slow")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert!(outcome.timed_out);
    assert_eq!(outcome.stop_reason, StopReason::Cancelled);
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn deadlines_hold_while_updates_keep_coming() {
    let dir = workspace("chatty");
    let client = AcpClient::builder(fake(&["chatty"]))
        .timeouts(Timeouts {
            prompt: Some(Duration::from_millis(200)),
            cancel_grace: Duration::from_millis(200),
            ..quick()
        })
        .connect()
        .await
        .unwrap();
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let mut turn = session.prompt_text("chatty").await.unwrap();
    // A reader slower than the agent, so an update is always waiting.
    let seen = tokio::time::timeout(Duration::from_secs(10), async {
        let mut seen = 0;
        while turn.next().await.is_some() {
            seen += 1;
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        seen
    })
    .await
    .expect("the deadlines end the turn however busy the stream");
    assert!(seen > 0);
    assert!(matches!(turn.outcome(), Some(Err(AcpError::Timeout(_)))));
    drop(turn);
    let report = tokio::time::timeout(Duration::from_secs(20), client.shutdown())
        .await
        .expect("shutdown finishes");
    assert!(report.is_clean());
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn dropping_every_handle_stops_an_agent_that_never_answers() {
    let dir = workspace("abandoned-agent");
    let client = AcpClient::builder(fake(&["chatty"]))
        .timeouts(quick())
        .connect()
        .await
        .unwrap();
    let processes = client.owned_processes().await;
    assert!(!processes.is_empty());
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let mut turn = session.prompt_text("chatty").await.unwrap();
    turn.next().await.expect("an update");
    // No shutdown: the turn, the session and the client are just dropped,
    // with the agent still talking and never answering.
    drop(turn);
    drop(session);
    drop(client);
    let stopped = tokio::time::timeout(Duration::from_secs(10), async {
        while processes
            .iter()
            .any(|p| agent_framework_sandbox::is_alive(p) != Some(false))
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(stopped.is_ok(), "the agent outlived every handle");
}

#[tokio::test]
async fn an_abandoned_selection_leaves_the_session_refusing_prompts() {
    let dir = workspace("abandoned-selection");
    let client = AcpClient::builder(fake(&["stops-reading"]))
        .timeouts(Timeouts {
            // Shutdown's `session/close` goes unanswered too.
            request: Duration::from_secs(1),
            ..quick()
        })
        .connect()
        .await
        .unwrap();
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    // The agent will never answer; the caller gives up first.
    assert!(tokio::time::timeout(
        Duration::from_millis(100),
        session.select_model("fake-deep")
    )
    .await
    .is_err());
    let refused = session.prompt_text("hello").await.unwrap_err();
    assert!(
        matches!(
            refused,
            AcpError::SelectionInterrupted {
                kind: SelectionKind::Model,
                ..
            }
        ),
        "{refused}"
    );
    let report = tokio::time::timeout(Duration::from_secs(20), client.shutdown())
        .await
        .expect("shutdown finishes");
    assert!(report.is_clean());
}

#[tokio::test]
async fn an_open_session_is_not_loaded_or_resumed_over_itself() {
    let dir = workspace("reopen");
    let client = connect(&[], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let id = session.id().to_string();
    let loaded = client
        .load_session(&id, SessionConfig::new(&dir))
        .await
        .map(|_| ())
        .unwrap_err();
    let resumed = client
        .resume_session(&id, SessionConfig::new(&dir))
        .await
        .map(|_| ())
        .unwrap_err();
    for refused in [loaded, resumed] {
        assert!(
            matches!(&refused, AcpError::SessionAlreadyOpen(open) if *open == id),
            "{refused}"
        );
    }
    // The open handle still gets its own updates.
    let (events, outcome) = session
        .prompt_text("still routed")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert!(text_of(&events).contains("still routed"));
    // Closed, it can be loaded again.
    session.close().await.unwrap();
    let (again, _) = client
        .load_session(&id, SessionConfig::new(&dir))
        .await
        .unwrap();
    assert_eq!(again.id(), id);
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_session_whose_opening_is_abandoned_can_be_opened_again() {
    let dir = workspace("abandoned-open");
    let client = connect(&[], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let id = session.id().to_string();
    session.close().await.unwrap();
    // Each call is polled once, so it is let go of before the agent can
    // answer, and then made again in full.
    let abandoned = client.resume_session(&id, SessionConfig::new(&dir));
    assert!(futures::FutureExt::now_or_never(abandoned).is_none());
    let resumed = client
        .resume_session(&id, SessionConfig::new(&dir))
        .await
        .unwrap();
    resumed.close().await.unwrap();
    let abandoned = client.load_session(&id, SessionConfig::new(&dir));
    assert!(futures::FutureExt::now_or_never(abandoned).is_none());
    let (loaded, _) = client
        .load_session(&id, SessionConfig::new(&dir))
        .await
        .unwrap();
    let (events, outcome) = loaded
        .prompt_text("loaded again")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert!(text_of(&events).contains("loaded again"));
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn an_abandoned_close_still_frees_the_session_id() {
    let dir = workspace("abandoned-close");
    let client = connect(&[], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let id = session.id().to_string();
    // Let go of while the agent has yet to acknowledge it.
    assert!(futures::FutureExt::now_or_never(session.close()).is_none());
    assert_eq!(session.close().await.unwrap(), CloseOutcome::AlreadyClosed);
    let (loaded, _) = client
        .load_session(&id, SessionConfig::new(&dir))
        .await
        .unwrap();
    let outcome = loaded
        .prompt_text("after close")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_shutdown_the_caller_stops_waiting_for_still_finishes() {
    let dir = workspace("abandoned-shutdown");
    let client = connect(&[], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let agent = client.owned_processes().await;
    assert!(!agent.is_empty());
    assert!(futures::FutureExt::now_or_never(client.shutdown()).is_none());
    // Later calls, concurrent ones included, wait for that same shutdown.
    let (first, second) = tokio::join!(client.shutdown(), client.shutdown());
    assert_eq!(first, second);
    assert_eq!(
        first.sessions,
        vec![(session.id().to_string(), CloseOutcome::Acknowledged)]
    );
    assert!(first.is_clean(), "{first:?}");
    assert!(client.owned_processes().await.is_empty());
    for process in &agent {
        assert_eq!(
            agent_framework_sandbox::is_alive(process),
            Some(false),
            "{process:?}"
        );
    }
}

#[tokio::test]
async fn a_late_answer_is_late_however_slowly_it_is_read() {
    let dir = workspace("late-answer");
    let client = AcpClient::builder(fake(&["late"]))
        .timeouts(Timeouts {
            prompt: Some(Duration::from_millis(200)),
            ..quick()
        })
        .connect()
        .await
        .unwrap();
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let turn = session.prompt_text("late").await.unwrap();
    // The agent answers at about half a second, past the deadline; the
    // reader comes back later still, so it never saw the deadline pass.
    tokio::time::sleep(Duration::from_secs(2)).await;
    let outcome = turn.finish().await.unwrap();
    assert!(outcome.timed_out);
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_turn_answered_in_time_is_not_timed_out_by_a_slow_reader() {
    let dir = workspace("slow-reader");
    let client = AcpClient::builder(fake(&[]))
        .timeouts(Timeouts {
            prompt: Some(Duration::from_secs(1)),
            ..quick()
        })
        .connect()
        .await
        .unwrap();
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let turn = session.prompt_text("in time").await.unwrap();
    // The agent answers at once; the reader comes back after the deadline.
    tokio::time::sleep(Duration::from_secs(2)).await;
    let (events, outcome) = turn.collect_all().await.unwrap();
    assert!(!outcome.timed_out);
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    assert!(text_of(&events).contains("in time"));
    // Nothing was cancelled, so nothing reaches the next turn.
    let next = session
        .prompt_text("next")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(next.stop_reason, StopReason::EndTurn);
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_turn_dropped_after_its_answer_leaves_nothing_for_the_next() {
    let dir = workspace("dropped-answered");
    let client = connect(&[], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let mut turn = session.prompt_text("first request").await.unwrap();
    // Time for the agent to answer, so the turn's updates are all queued.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(turn.next().await.is_some());
    drop(turn);
    let (events, outcome) = session
        .prompt_text("second request")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    let text = text_of(&events);
    assert!(!text.contains("first request"), "{text}");
    assert!(text.contains("second request"), "{text}");
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn selections_on_one_session_run_one_at_a_time() {
    let dir = workspace("serial-selection");
    let client = connect(&[], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let other = session.clone();
    let mut first = Box::pin(session.select_model("fake-deep"));
    assert!(futures::poll!(&mut first).is_pending());
    // Started from another handle while the first is outstanding, then let
    // go of: it waited its turn, so it never reached the agent.
    let mut second = Box::pin(other.select_model("fake-fast"));
    assert!(futures::poll!(&mut second).is_pending());
    first.await.unwrap();
    drop(second);
    assert_eq!(session.selected_model().as_deref(), Some("fake-deep"));
    let (events, _) = session
        .prompt_text("which model")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert!(
        text_of(&events).contains("[fake-deep]"),
        "{}",
        text_of(&events)
    );
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_prompt_waits_for_a_selection_in_progress() {
    let dir = workspace("prompt-after-selection");
    let client = connect(&[], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let other = session.clone();
    let mut selecting = Box::pin(session.select_model("fake-deep"));
    assert!(futures::poll!(&mut selecting).is_pending());
    // Sent from another handle while the selection is with the agent: it
    // waits for the answer rather than running on an unknown model.
    let (selected, turn) = tokio::join!(selecting, other.prompt_text("which model"));
    selected.unwrap();
    let (events, _) = turn.unwrap().collect_all().await.unwrap();
    assert!(
        text_of(&events).contains("[fake-deep]"),
        "{}",
        text_of(&events)
    );
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_prompt_is_refused_once_the_agent_reports_another_model() {
    let dir = workspace("model-drift");
    let client = connect(&["model-drift"], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    session.select_model("fake-deep").await.unwrap();
    let (events, outcome) = session
        .prompt_text("first")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert!(text_of(&events).contains("[fake-deep]"));
    // The agent went back to its first model at the end of the turn.
    assert_eq!(outcome.reported_model.as_deref(), Some("fake-fast"));
    let refused = session.prompt_text("second").await.map(|_| ()).unwrap_err();
    assert!(
        matches!(
            &refused,
            AcpError::SelectionNotApplied { requested, reported, .. }
                if requested == "fake-deep" && reported.as_deref() == Some("fake-fast")
        ),
        "{refused}"
    );
    // Selecting again puts it right.
    session.select_model("fake-deep").await.unwrap();
    let (events, _) = session
        .prompt_text("third")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert!(text_of(&events).contains("[fake-deep]"));
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_cancel_the_agent_never_reads_gives_up_within_its_grace() {
    let dir = workspace("unread-cancel");
    let client = AcpClient::builder(fake(&["stops-reading"]))
        .timeouts(Timeouts {
            cancel_grace: Duration::from_millis(200),
            request: Duration::from_secs(1),
            ..quick()
        })
        .connect()
        .await
        .unwrap();
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    // Each cancellation is small; once the pipe to the agent is full, the
    // next one cannot be written and gives up rather than waiting.
    let gave_up = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let Err(error) = session.cancel().await {
                return error;
            }
        }
    })
    .await
    .expect("a cancellation stops waiting for an agent that does not read");
    assert!(
        matches!(&gave_up, AcpError::Timeout(method) if method == "session/cancel"),
        "{gave_up}"
    );
    let report = tokio::time::timeout(Duration::from_secs(30), client.shutdown())
        .await
        .expect("shutdown finishes");
    assert!(report.is_clean(), "{report:?}");
}

#[tokio::test]
async fn an_abandoned_load_does_not_replay_into_the_session_opened_after_it() {
    let dir = workspace("abandoned-load");
    let client = connect(&["late"], Host::new(PermissionDecision::AllowOnce)).await;
    let first = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let id = first.id().to_string();
    first.close().await.unwrap();
    // Let go of the load while the agent is part way through its replay.
    let abandoned = tokio::time::timeout(
        Duration::from_millis(150),
        client.load_session(&id, SessionConfig::new(&dir)),
    )
    .await;
    assert!(abandoned.is_err());
    let resumed = client
        .resume_session(&id, SessionConfig::new(&dir))
        .await
        .unwrap();
    let (events, _) = resumed
        .prompt_text("quick")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    // Only this turn's work: none of the abandoned load's history.
    assert!(
        !text_of(&events).contains("Earlier"),
        "{}",
        text_of(&events)
    );
    assert!(
        events
            .iter()
            .all(|e| e.raw.get("toolCallId").and_then(|v| v.as_str()) != Some("call-replayed")),
        "{events:?}"
    );
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn updates_sent_before_a_new_session_is_answered_count_towards_its_state() {
    let dir = workspace("early-config");
    let client = connect(&["early-config"], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let models = session.models().expect("the catalog came in an update");
    assert_eq!(models.current.as_deref(), Some("fake-fast"));
    session.select_model("fake-deep").await.unwrap();
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_closed_handle_cannot_act_on_the_session_reopened_under_its_id() {
    let dir = workspace("stale-handle");
    let client = connect(&["slow"], Host::new(PermissionDecision::AllowOnce)).await;
    let old = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let id = old.id().to_string();
    old.close().await.unwrap();
    let (new, _) = client
        .load_session(&id, SessionConfig::new(&dir))
        .await
        .unwrap();
    new.select_model("fake-deep").await.unwrap();
    for refused in [
        old.select_model("fake-fast").await.unwrap_err(),
        old.prompt_text("quick").await.map(|_| ()).unwrap_err(),
    ] {
        assert!(
            matches!(&refused, AcpError::SessionClosed(closed) if *closed == id),
            "{refused}"
        );
    }
    let (events, _) = new
        .prompt_text("quick check")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert!(
        text_of(&events).contains("[fake-deep]"),
        "{}",
        text_of(&events)
    );
    // The old handle's cancel does not reach the new session's turn.
    let mut turn = new.prompt_text("held").await.unwrap();
    old.cancel().await.unwrap();
    let ended = tokio::time::timeout(Duration::from_millis(500), async {
        while turn.next().await.is_some() {}
    })
    .await;
    assert!(
        ended.is_err(),
        "the turn was cancelled through the old handle"
    );
    turn.cancel().await.unwrap();
    assert_eq!(
        turn.finish().await.unwrap().stop_reason,
        StopReason::Cancelled
    );
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn one_turn_at_a_time() {
    let dir = workspace("one-turn");
    let client = connect(&["slow"], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let turn = session.prompt_text("first").await.unwrap();
    assert!(matches!(
        session.prompt_text("second").await.unwrap_err(),
        AcpError::TurnInProgress
    ));
    drop(turn);
    client.shutdown().await;
}

#[tokio::test]
async fn a_dropped_turn_holds_the_session_until_the_agent_has_stopped() {
    let dir = workspace("dropped-turn");
    let host = Host::new(PermissionDecision::AllowOnce);
    let client = connect(&["slow"], host.clone()).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let mut turn = session.prompt_text("slow first").await.unwrap();
    // The agent is under way: its first update has arrived.
    turn.next().await.expect("an update");
    drop(turn);

    // Until the agent answers the cancelled prompt, the old turn owns the
    // session, so the cancel cannot land on a new one.
    assert!(matches!(
        session.prompt_text("quick second").await.unwrap_err(),
        AcpError::TurnInProgress
    ));
    let second = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            match session.prompt_text("quick second").await {
                Ok(turn) => break turn,
                Err(AcpError::TurnInProgress) => {
                    tokio::time::sleep(Duration::from_millis(10)).await
                }
                Err(other) => panic!("{other}"),
            }
        }
    })
    .await
    .expect("the dropped turn is drained");
    let (events, outcome) = second.collect_all().await.unwrap();
    assert_eq!(outcome.stop_reason, StopReason::EndTurn);
    let text = text_of(&events);
    assert!(text.contains("Working on: quick second"), "{text}");
    assert!(!text.contains("slow first"), "{text}");
    assert_eq!(notes(&dir), "quick second\n");
    assert_eq!(host.prompts(), 1);
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn a_prompt_the_agent_never_reads_times_out_and_shutdown_still_finishes() {
    let dir = workspace("stops-reading");
    let client = AcpClient::builder(fake(&["stops-reading"]))
        .timeouts(Timeouts {
            prompt: Some(Duration::from_millis(300)),
            ..quick()
        })
        .connect()
        .await
        .unwrap();
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    // Far more than a pipe holds, so the write itself blocks.
    let big = "x".repeat(8 << 20);
    let started = std::time::Instant::now();
    let refused = tokio::time::timeout(Duration::from_secs(10), session.prompt_text(big))
        .await
        .expect("the prompt timeout covers sending")
        .unwrap_err();
    assert!(matches!(refused, AcpError::Timeout(_)), "{refused}");
    assert!(started.elapsed() < Duration::from_secs(5));
    // The half-written prompt closed the agent's input, so nothing more
    // is written after it.
    assert!(session.prompt_text("again").await.is_err());
    let report = tokio::time::timeout(Duration::from_secs(20), client.shutdown())
        .await
        .expect("shutdown is not held up by the stalled write");
    assert!(report.is_clean());
}

#[tokio::test]
async fn a_session_close_without_support_is_reported() {
    let dir = workspace("no-close");
    let client = connect(&["no-close"], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    assert_eq!(session.close().await.unwrap(), CloseOutcome::NotSupported);
    assert_eq!(session.close().await.unwrap(), CloseOutcome::AlreadyClosed);
    let report = client.shutdown().await;
    assert!(report.sessions.is_empty());
    assert!(report.is_clean());
}

#[tokio::test]
async fn a_hung_shutdown_is_forced_within_the_policy() {
    let dir = workspace("hung");
    let client = AcpClient::builder(fake(&["hung-shutdown"]))
        .timeouts(Timeouts {
            drain: Duration::from_millis(200),
            shutdown: ShutdownPolicy {
                exit_grace: Duration::from_millis(300),
                term_grace: Duration::from_millis(300),
            },
            ..quick()
        })
        .connect()
        .await
        .unwrap();
    client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let started = std::time::Instant::now();
    let report = client.shutdown().await;
    assert!(!report.process.exited_within_grace);
    assert!(!report.process.killed.is_empty(), "{report:?}");
    assert!(report.is_clean(), "{report:?}");
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn helpers_outliving_an_acknowledged_close_are_stopped_and_nothing_else_is() {
    use agent_framework_acp::ProcessIdentity;

    fn identity(pid: u32) -> ProcessIdentity {
        let raw = std::fs::read_to_string(format!("/proc/{pid}/stat")).unwrap();
        let after = &raw[raw.rfind(')').unwrap() + 1..];
        ProcessIdentity {
            pid,
            start_time: after
                .split_whitespace()
                .nth(19)
                .and_then(|s| s.parse().ok()),
            name: None,
        }
    }
    async fn helper_pid(file: &Path) -> u32 {
        for _ in 0..300 {
            if let Some(pid) = std::fs::read_to_string(file)
                .ok()
                .and_then(|t| t.lines().next().and_then(|l| l.trim().parse().ok()))
            {
                return pid;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("no helper pid in {}", file.display());
    }
    async fn gone(id: &ProcessIdentity) -> bool {
        for _ in 0..200 {
            if agent_framework_sandbox::is_alive(id) == Some(false) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        false
    }

    let dir = workspace("helpers");
    let mut unrelated = std::process::Command::new("sleep")
        .arg("300")
        .current_dir(&dir)
        .spawn()
        .unwrap();
    let unrelated_id = identity(unrelated.id());

    let start = |tag: &str| {
        let pidfile = dir.join(format!("{tag}.pids"));
        let command = fake(&["detached-helper"]).env("AF_FAKE_HELPER_PIDFILE", &pidfile);
        (command, pidfile)
    };
    let (first_command, first_pids) = start("first");
    let (second_command, second_pids) = start("second");
    let first = AcpClient::builder(first_command)
        .timeouts(quick())
        .connect()
        .await
        .unwrap();
    let second = AcpClient::builder(second_command)
        .timeouts(quick())
        .connect()
        .await
        .unwrap();
    first.new_session(SessionConfig::new(&dir)).await.unwrap();
    second.new_session(SessionConfig::new(&dir)).await.unwrap();
    let first_helper = identity(helper_pid(&first_pids).await);
    let second_helper = identity(helper_pid(&second_pids).await);
    assert!(first.owned_processes().await.contains(&first_helper));
    assert!(!first.owned_processes().await.contains(&second_helper));

    let report = first.shutdown().await;
    assert!(matches!(report.sessions[0].1, CloseOutcome::Acknowledged));
    assert!(
        report.process.signalled.contains(&first_helper),
        "the helper outlived the acknowledged close and was stopped: {report:?}"
    );
    assert!(report.is_clean(), "{report:?}");
    assert!(gone(&first_helper).await);
    assert_eq!(
        agent_framework_sandbox::is_alive(&second_helper),
        Some(true),
        "another session's helper"
    );
    assert_eq!(
        agent_framework_sandbox::is_alive(&unrelated_id),
        Some(true),
        "an unrelated worker"
    );

    assert!(second.shutdown().await.is_clean());
    assert!(gone(&second_helper).await);
    assert_eq!(agent_framework_sandbox::is_alive(&unrelated_id), Some(true));
    unrelated.kill().unwrap();
    unrelated.wait().unwrap();
}

#[tokio::test]
async fn the_agent_adapter_will_not_continue_a_session_by_starting_afresh() {
    let dir = workspace("agent-no-resume");
    let agent = AcpAgent::builder(fake(&["no-resume"]))
        .cwd(&dir)
        .permission_handler(Host::new(PermissionDecision::AllowOnce))
        .timeouts(quick())
        .build();
    let mut session = agent.create_session();
    agent
        .run(vec![Message::user("first")], Some(&mut session))
        .await
        .unwrap();
    // The agent cannot take this session up again, so the follow-up is
    // refused rather than run without its history.
    let refused = agent
        .run(vec![Message::user("second")], Some(&mut session))
        .await
        .unwrap_err();
    assert!(refused.to_string().contains("session/resume"), "{refused}");
    assert_eq!(notes(&dir), "first\n");
}

#[tokio::test]
async fn the_agent_adapter_refuses_content_it_cannot_send() {
    use agent_framework_core::types::{Content, DataContent, Role};
    let dir = workspace("agent-image");
    let agent = AcpAgent::builder(fake(&[]))
        .cwd(&dir)
        .permission_handler(Host::new(PermissionDecision::AllowOnce))
        .timeouts(quick())
        .build();
    let picture = Message::with_contents(
        Role::user(),
        vec![
            Content::text("what is in this picture?"),
            Content::Data(DataContent::from_bytes(b"\x89PNG", "image/png")),
        ],
    );
    // The fake agent does not take images: the run says so, and nothing
    // runs without the picture.
    let refused = agent.run(vec![picture], None).await.unwrap_err();
    assert!(refused.to_string().contains("images"), "{refused}");
    assert_eq!(notes(&dir), "");
}

#[tokio::test]
async fn the_agent_adapter_runs_resumes_and_records() {
    let dir = workspace("agent");
    let agent = AcpAgent::builder(fake(&[]))
        .name("fake")
        .cwd(&dir)
        .model("fake-deep")
        .permission_handler(Host::new(PermissionDecision::AllowOnce))
        .timeouts(quick())
        .build();
    let mut session = agent.create_session();
    let response = agent
        .run(vec![Message::user("first")], Some(&mut session))
        .await
        .unwrap();
    assert!(
        response.text().contains("Working on: first"),
        "{}",
        response.text()
    );
    let id = session.service_session_id().unwrap().to_string();
    let props = &response.additional_properties;
    assert_eq!(props["acp.selected_model"], "fake-deep");
    assert_eq!(props["acp.reported_model"], "fake-deep");
    assert_eq!(props["acp.stop_reason"], "end_turn");
    assert_eq!(props["acp.shutdown"]["survivors"], serde_json::json!([]));
    assert_eq!(props["acp.permissions"][0]["source"], "host");
    let usage = response.usage_details.clone().unwrap_or_default();
    assert_eq!(usage.total_token_count, Some(46));

    // The next run resumes the same ACP session.
    let again = agent
        .run(vec![Message::user("second")], Some(&mut session))
        .await
        .unwrap();
    assert_eq!(session.service_session_id(), Some(id.as_str()));
    assert!(again.text().contains("Working on: second"));
    assert_eq!(notes(&dir), "first\nsecond\n");

    // Streaming yields the text before the final record.
    let mut stream = agent
        .run_stream(vec![Message::user("third")], None, None)
        .await
        .unwrap();
    let mut text = String::new();
    let mut last = None;
    while let Some(update) = stream.next().await {
        let update = update.unwrap();
        text.push_str(&update.text());
        last = Some(update);
    }
    assert!(text.contains("Working on: third"));
    assert!(last
        .unwrap()
        .additional_properties
        .contains_key("acp.shutdown"));
}

#[tokio::test]
async fn the_agent_adapter_surfaces_setup_failures() {
    let dir = workspace("agent-fail");
    let agent = AcpAgent::builder(fake(&["auth-required"]))
        .cwd(&dir)
        .timeouts(quick())
        .build();
    let error = agent.run(vec![Message::user("x")], None).await.unwrap_err();
    assert!(
        matches!(
            error,
            agent_framework_core::Error::ServiceInvalidAuth { .. }
        ),
        "{error:?}"
    );
    let missing = AcpAgent::builder(AgentCommand::new("/nonexistent/acp-agent"))
        .cwd(&dir)
        .build();
    assert!(missing.run(vec![Message::user("x")], None).await.is_err());
}

#[tokio::test]
async fn a_legacy_selection_the_agent_reports_otherwise_stops_the_next_prompt() {
    let dir = workspace("legacy-drift");
    let client = connect(
        &["legacy-models", "model-drift"],
        Host::new(PermissionDecision::AllowOnce),
    )
    .await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    session.select_model("fake-deep").await.unwrap();
    let (events, _) = session
        .prompt_text("first")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert!(text_of(&events).contains("[fake-deep]"));
    // The agent then reported its first model: the accepted selection was
    // not what it ran on, and the next prompt is refused.
    let refused = session.prompt_text("second").await.map(|_| ()).unwrap_err();
    assert!(
        matches!(
            &refused,
            AcpError::SelectionNotApplied { requested, reported, .. }
                if requested == "fake-deep" && reported.as_deref() == Some("fake-fast")
        ),
        "{refused}"
    );
    assert!(matches!(
        session.selection(SelectionKind::Model),
        SelectionStatus::Failed(_)
    ));
    client.shutdown().await;
}

#[tokio::test]
async fn a_selection_is_refused_while_a_turn_runs() {
    let dir = workspace("select-in-turn");
    let client = connect(&["slow"], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let mut turn = session.prompt_text("held").await.unwrap();
    turn.next().await.unwrap();
    // From another handle, mid-turn: the turn keeps the model it began on.
    let refused = session.clone().select_model("fake-deep").await.unwrap_err();
    assert!(matches!(refused, AcpError::TurnInProgress), "{refused}");
    assert!(matches!(
        session.selection(SelectionKind::Model),
        SelectionStatus::Unset
    ));
    turn.cancel().await.unwrap();
    turn.finish().await.unwrap();
    session.select_model("fake-deep").await.unwrap();
    assert_eq!(session.selected_model().as_deref(), Some("fake-deep"));
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn an_abandoned_selection_is_not_overtaken_by_the_next() {
    let dir = workspace("abandoned-select");
    let client = connect(&["slow-select"], Host::new(PermissionDecision::AllowOnce)).await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    // Sent, then let go of; the agent applies it 300 ms later.
    let mut abandoned = Box::pin(session.select_model("fake-deep"));
    assert!(futures::poll!(&mut abandoned).is_pending());
    drop(abandoned);
    // The next selection waits for the agent to answer the first, so it is
    // the one in effect afterwards.
    session.select_model("fake-fast").await.unwrap();
    tokio::time::sleep(Duration::from_millis(400)).await;
    let (events, _) = session
        .prompt_text("which model")
        .await
        .unwrap()
        .collect_all()
        .await
        .unwrap();
    assert!(
        text_of(&events).contains("[fake-fast]"),
        "{}",
        text_of(&events)
    );
    assert!(client.shutdown().await.is_clean());
}

#[tokio::test]
async fn closing_without_session_close_cancels_the_turn_and_keeps_the_id_until_it_ends() {
    let dir = workspace("close-in-turn");
    let client = connect(
        &["slow", "no-close"],
        Host::new(PermissionDecision::AllowOnce),
    )
    .await;
    let session = client.new_session(SessionConfig::new(&dir)).await.unwrap();
    let id = session.id().to_string();
    let mut turn = session.prompt_text("held").await.unwrap();
    turn.next().await.unwrap();
    assert_eq!(session.close().await.unwrap(), CloseOutcome::NotSupported);
    // The turn still holds the id: the agent may still be sending for it.
    let early = tokio::time::timeout(
        Duration::from_millis(300),
        client.load_session(&id, SessionConfig::new(&dir)),
    )
    .await;
    assert!(early.is_err(), "the id was reopened while its turn ran");
    // The close cancelled the turn, which the agent does not end otherwise.
    let outcome = tokio::time::timeout(Duration::from_secs(5), turn.finish())
        .await
        .expect("the close cancelled the turn")
        .unwrap();
    assert_eq!(outcome.stop_reason, StopReason::Cancelled);
    // Ended, the turn gave the id up.
    let (reopened, _) = client
        .load_session(&id, SessionConfig::new(&dir))
        .await
        .unwrap();
    reopened
        .prompt_text("quick")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert!(client.shutdown().await.is_clean());
}

fn shell(script: &str) -> AgentCommand {
    AgentCommand::new("sh").args(["-c", script])
}

#[tokio::test]
async fn an_agent_that_exits_at_start_is_reported_with_what_it_wrote() {
    let failed = AcpClient::builder(shell("echo 'not signed in' >&2; exit 3"))
        .timeouts(quick())
        .connect()
        .await
        .unwrap_err();
    assert!(
        matches!(&failed, AcpError::ConnectionClosed { stderr } if stderr.contains("not signed in")),
        "{failed:?}"
    );
}

#[tokio::test]
async fn an_agent_too_slow_to_initialize_times_out_rather_than_closing() {
    let failed = AcpClient::builder(shell("echo 'still loading' >&2; exec sleep 30"))
        .timeouts(Timeouts {
            initialize: Duration::from_millis(300),
            ..quick()
        })
        .connect()
        .await
        .unwrap_err();
    assert!(
        matches!(&failed, AcpError::Timeout(method) if method == "initialize"),
        "{failed:?}"
    );
}

#[tokio::test]
async fn a_resumed_run_never_puts_an_earlier_runs_finished_call_to_the_host() {
    let dir = workspace("agent-resume-ledger");
    let host = Host::new(PermissionDecision::AllowOnce);
    let agent = AcpAgent::builder(fake(&["replay-bug"]))
        .cwd(&dir)
        .permission_handler(host.clone())
        .timeouts(quick())
        .build();
    let mut session = agent.create_session();
    agent
        .run(vec![Message::user("first")], Some(&mut session))
        .await
        .unwrap();
    assert_eq!(host.prompts(), 1);
    let id = session.service_session_id().unwrap().to_string();
    let kept = session
        .state
        .get(agent_framework_acp::state_keys::FINISHED_CALLS)
        .unwrap();
    assert_eq!(kept[&id].as_array().map(Vec::len), Some(1), "{kept}");

    // The next run is a new process that resumes the session, with no
    // history replayed, and re-asks about the call the first run finished.
    let again = agent
        .run(vec![Message::user("second")], Some(&mut session))
        .await
        .unwrap();
    assert!(
        again.text().contains("[re-asked call-") && again.text().contains(": reject]"),
        "{}",
        again.text()
    );
    assert_eq!(host.prompts(), 2, "only the new call reached the host");
    assert_eq!(notes(&dir), "first\nsecond\n");
    let kept = session
        .state
        .get(agent_framework_acp::state_keys::FINISHED_CALLS)
        .unwrap();
    assert_eq!(kept[&id].as_array().map(Vec::len), Some(2), "{kept}");
}
