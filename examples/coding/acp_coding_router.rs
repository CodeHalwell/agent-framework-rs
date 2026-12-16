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
//! - the agent working on a scratch copy of the workspace, and an
//!   independent check of its edit there, recorded in a [`LearningStore`];
//! - a [`RunJournal`] attempt that claims the edit before applying it to the
//!   workspace, so a restart could not apply it twice, and that records a
//!   failed check as a failed attempt;
//! - a reviewer's rating changing the next route for that task class, and
//!   no other.

use std::collections::BTreeMap;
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

    // The agent works on a scratch copy of the workspace; its edit reaches
    // the workspace itself only once it has been checked and claimed.
    let workspace = root.join("workspace");
    std::fs::create_dir_all(&workspace)?;
    std::fs::write(workspace.join("notes.txt"), "Scheduler notes\n")?;
    let scratch = root.join("run-1");
    copy_files(&workspace, &scratch)?;

    // Run it, journalled.
    let attempt = journal.begin(&selection)?;
    let host = Arc::new(Host::default());
    let client = AcpClient::builder(command_for(&selection)?)
        .permission_handler(host.clone())
        .connect()
        .await?;
    let session = client
        .new_session(SessionConfig::new(&scratch).model(&selection.chosen.model))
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
    let verified = verify(&scratch);
    if verified {
        // Claim the edit before applying it: should this process die in
        // between, recovery finds the claim and never applies it again.
        let patch = changed_files(&workspace, &scratch)?;
        let digest = edit_digest(&serde_json::to_vec(&patch)?);
        match journal.claim_edit("run-1", attempt, &digest)? {
            EditClaim::Claimed => {
                for (name, content) in &patch {
                    std::fs::write(workspace.join(name), content)?;
                }
            }
            EditClaim::AlreadyApplied { attempt: earlier } => {
                println!("  attempt {earlier} already applied this edit; not applying it again");
            }
        }
        journal.finish("run-1", attempt, AttemptOutcome::Succeeded)?;
    } else {
        // Nothing reached the workspace, and the run stays open to another
        // attempt.
        let reason = "the independent check failed".to_string();
        journal.finish("run-1", attempt, AttemptOutcome::Failed { reason })?;
    }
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

fn verify(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("notes.txt"))
        .is_ok_and(|text| text.contains("Make the scheduler run dependencies first."))
}

/// Copies the workspace's files into a fresh scratch directory. The
/// workspace here is flat; a real host would copy the whole tree, or use a
/// git worktree.
fn copy_files(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            std::fs::copy(entry.path(), to.join(entry.file_name()))?;
        }
    }
    Ok(())
}

/// The agent's patch: each file in `scratch` whose content differs from the
/// workspace's, with its new content. Kept in name order, so that the same
/// patch always has the same digest. (Deletions are not looked for; this
/// agent only edits.)
fn changed_files(workspace: &Path, scratch: &Path) -> std::io::Result<BTreeMap<String, Vec<u8>>> {
    let mut patch = BTreeMap::new();
    for entry in std::fs::read_dir(scratch)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let content = std::fs::read(entry.path())?;
        let before = std::fs::read(workspace.join(entry.file_name())).ok();
        if before.as_ref() != Some(&content) {
            patch.insert(entry.file_name().to_string_lossy().into_owned(), content);
        }
    }
    Ok(patch)
}
