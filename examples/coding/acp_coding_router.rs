//! Route coding tasks to subscription agents over ACP, verify the work
//! independently, and let the result steer the next route. No credentials:
//! every "provider" here is this example relaunched as the crate's fake ACP
//! agent.
//!
//! ```sh
//! cargo run -p agent-framework-examples --example acp_coding_router
//! ```
//!
//! What it shows:
//!
//! - a subscription-only [`Router`] that leaves a paid API out, and says why;
//! - an ACP session on the chosen candidate's exact model, its permission
//!   requests decided by the host, and a clean shutdown report;
//! - a [`RunJournal`] attempt with its edit claimed, so a restart could not
//!   apply it twice;
//! - an independent check of the edit, recorded in a [`LearningStore`];
//! - a reviewer's rating changing the next route for that task class, and
//!   no other.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use agent_framework::acp::{
    fake_agent, AcpClient, AgentCommand, PermissionDecision, PermissionHandler, PermissionRequest,
    SessionConfig,
};
use agent_framework::learning::{
    LearningStore, Outcome, Rating, Scoring, SignalKey, Verification, View,
};
use agent_framework::router::{
    edit_digest, AttemptOutcome, Billing, Candidate, EditClaim, Policy, Router, RunJournal,
    Selection, Task,
};
use async_trait::async_trait;

const AS_AGENT: &str = "--as-fake-agent";

/// Allows edits once, refuses anything else, and counts what it was asked.
#[derive(Default)]
struct Host {
    asked: AtomicUsize,
}

#[async_trait]
impl PermissionHandler for Host {
    async fn decide(&self, request: &PermissionRequest) -> PermissionDecision {
        self.asked.fetch_add(1, Ordering::SeqCst);
        println!(
            "    approval asked: call {} ({}) on {:?}",
            request.tool_call_id,
            request.tool_name.as_deref().unwrap_or("tool"),
            request
                .locations
                .iter()
                .map(|l| &l.path)
                .collect::<Vec<_>>()
        );
        if request.kind == Some(agent_framework::acp::schema::ToolKind::Edit) {
            PermissionDecision::AllowOnce
        } else {
            PermissionDecision::RejectOnce
        }
    }
}

fn main() {
    // Relaunched as the agent: speak ACP on stdio and nothing else.
    let mut args = std::env::args().skip(1);
    if args.next().as_deref() == Some(AS_AGENT) {
        std::process::exit(fake_agent::run(args));
    }
    tokio::runtime::Runtime::new()
        .expect("a tokio runtime")
        .block_on(run())
        .expect("the example runs");
}

/// The command that starts a candidate's agent. Here every subscription
/// candidate is the fake agent; a real host would use
/// `agent_framework::acp::providers::CODEX.subscription_command()` and so on.
fn command_for(_selection: &Selection) -> std::io::Result<AgentCommand> {
    Ok(AgentCommand::new(std::env::current_exe()?).arg(AS_AGENT))
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::env::temp_dir().join(format!("af-acp-router-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let router = Router::new(
        vec![
            Candidate::new("codex", "fake-fast", Billing::Subscription).capability("edit"),
            Candidate::new("claude-code", "fake-deep", Billing::Subscription).capability("edit"),
            Candidate::new("openai", "gpt-5.3", Billing::PaidApi).capability("edit"),
        ],
        Policy::subscription_only(),
    );
    // A reviewer's rating counts twice as much as one automated check here.
    let mut store = LearningStore::open(root.join("learning.json"))?.with_scoring(Scoring {
        rating_weight: 2.0,
        ..Scoring::default()
    });
    let mut journal = RunJournal::open(root.join("runs.json"))?;

    let task = Task::new("platform", "scheduler-repair", "run-1").requires("edit");
    let selection = router.route(&task, &store.scores(View::Real))?;
    println!("Route for run-1:\n{}", selection.explain());

    // Run it, journalled.
    let workspace = root.join("run-1");
    std::fs::create_dir_all(&workspace)?;
    let attempt = journal.begin(&selection)?;
    let host = Arc::new(Host::default());
    let client = AcpClient::builder(command_for(&selection)?)
        .permission_handler(host.clone())
        .connect()
        .await?;
    let session = client
        .new_session(SessionConfig::new(&workspace).model(&selection.chosen.model))
        .await?;
    let (_, outcome) = session
        .prompt_text("Make the scheduler run dependencies first.")
        .await?
        .collect_all()
        .await?;
    let report = client.shutdown().await;
    println!(
        "  selected {}, reported {:?}, stop {:?}, approvals asked {}, clean shutdown {}, survivors {}",
        selection.chosen.model,
        outcome.reported_model,
        outcome.stop_reason,
        host.asked.load(Ordering::SeqCst),
        report.is_clean(),
        report.process.survivors.len()
    );

    // Check the work ourselves rather than trusting the agent's account.
    let edited = std::fs::read(workspace.join("notes.txt")).unwrap_or_default();
    let claim = journal.claim_edit("run-1", attempt, &edit_digest(&edited))?;
    assert_eq!(claim, EditClaim::Claimed);
    let verified = verify(&workspace);
    journal.finish("run-1", attempt, AttemptOutcome::Succeeded)?;
    let key = SignalKey::new(&task.key, &selection.chosen, "run-1");
    store.record_verification(Verification::new(
        "run-1:check",
        key.clone(),
        if verified {
            Outcome::Passed
        } else {
            Outcome::Failed
        },
        "file check",
    ))?;
    println!("  independent check passed: {verified}");

    // The reviewer disagrees with the approach.
    store.record_rating(Rating::down("run-1:review", key).note("patched the symptom"))?;
    let before = selection.chosen.clone();
    let next = router.route(
        &Task::new("platform", "scheduler-repair", "run-2").requires("edit"),
        &store.scores(View::Real),
    )?;
    let other = router.route(
        &Task::new("platform", "ledger-repair", "run-3").requires("edit"),
        &store.scores(View::Real),
    )?;
    println!("\nAfter the rating:\n{}", next.explain());
    println!(
        "scheduler-repair: {before} -> {}; ledger-repair still {}",
        next.chosen, other.chosen
    );
    std::fs::remove_dir_all(&root)?;
    Ok(())
}

fn verify(workspace: &Path) -> bool {
    std::fs::read_to_string(workspace.join("notes.txt"))
        .is_ok_and(|text| text.contains("Make the scheduler run dependencies first."))
}
