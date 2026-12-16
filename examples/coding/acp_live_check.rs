//! Opt-in live check: give two small repair tasks to every coding agent
//! signed in on this machine over ACP, apply each agent's patch to a fresh
//! copy of the fixture, verify it there with the original tests, and record
//! the results as routing evidence.
//!
//! It uses each provider's own sign-in (billing variables such as
//! `OPENAI_API_KEY` are removed from the agent's environment), so it costs
//! subscription usage, not API credit. Nothing runs unless asked:
//!
//! ```sh
//! AF_ACP_LIVE=1 cargo run -p agent-framework-examples --example acp_live_check
//! ```
//!
//! Optional settings:
//!
//! - `AF_ACP_LIVE_PROVIDERS=codex,claude-code` — only these (default: every
//!   provider whose agent is installed: Codex, Claude Code, Copilot, Gemini
//!   CLI, Antigravity).
//! - `AF_ACP_MODEL_CODEX=gpt-5.3-codex` (one per provider, upper-cased, `-`
//!   as `_`) — select this exact model; the run fails rather than use another.
//! - `AF_ACP_LIVE_AGENT=/path/to/agent` — run that command as the only
//!   provider instead, for trying the check against any ACP agent.
//! - `AF_ACP_LIVE_TIMEOUT_SECS=900` — the limit on one turn, and on the
//!   test run that verifies it.
//!
//! The check fails (exit 1) if any agent's call reaches the host for
//! approval twice, or any process an agent or the verifying test run
//! started is still running after it was shut down. Where the platform
//! cannot look for such processes, it says so rather than report none.
//! Agents that are signed out are reported and skipped.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_framework::acp::fs::RootedFileSystem;
use agent_framework::acp::schema::{StopReason, ToolKind};
use agent_framework::acp::{
    providers, AcpClient, AcpError, AgentCommand, PermissionDecision, PermissionHandler,
    PermissionRequest, SessionConfig, Timeouts,
};
use agent_framework::learning::{LearningStore, Outcome, SignalKey, Verification, View};
use agent_framework::router::{CandidateId, TaskKey};
use agent_framework::sandbox::{
    ExecutionBoundary, LaunchSpec, LocalProcessBoundary, ShutdownPolicy,
};
use async_trait::async_trait;
use serde_json::Value;

struct Fixture {
    class: &'static str,
    prompt: &'static str,
    lib: &'static str,
    test_name: &'static str,
    tests: &'static str,
}

const MANIFEST: &str = r#"[package]
name = "fixture"
version = "0.1.0"
edition = "2021"

[workspace]
"#;

const SCHEDULER: Fixture = Fixture {
    class: "dependency-scheduler-repair",
    prompt: "This crate's `schedule` function should order tasks so that every task comes \
             after the tasks it depends on, but its tests fail. Fix `src/lib.rs` so that \
             `cargo test` passes. Do not change anything under `tests/`.",
    lib: r#"use std::collections::{BTreeMap, BTreeSet};

/// Orders the tasks so that each comes after everything it depends on.
/// `deps[t]` lists the tasks `t` depends on. On a cycle, returns the tasks
/// that could not be scheduled.
pub fn schedule(deps: &BTreeMap<String, Vec<String>>) -> Result<Vec<String>, Vec<String>> {
    let mut nodes: BTreeSet<&str> = BTreeSet::new();
    for (task, needs) in deps {
        nodes.insert(task);
        for need in needs {
            nodes.insert(need);
        }
    }
    let mut waiting: BTreeMap<&str, usize> = nodes.iter().map(|n| (*n, 0)).collect();
    for needs in deps.values() {
        for need in needs {
            *waiting.get_mut(need.as_str()).unwrap() += 1;
        }
    }
    let mut ready: Vec<&str> = waiting
        .iter()
        .filter(|(_, count)| **count == 0)
        .map(|(node, _)| *node)
        .collect();
    let mut order = Vec::new();
    while let Some(next) = ready.pop() {
        order.push(next.to_string());
        for need in deps.get(next).into_iter().flatten() {
            let count = waiting.get_mut(need.as_str()).unwrap();
            *count -= 1;
            if *count == 0 {
                ready.push(need);
            }
        }
    }
    if order.len() < nodes.len() {
        let done: BTreeSet<&str> = order.iter().map(String::as_str).collect();
        return Err(nodes.into_iter().filter(|n| !done.contains(n)).map(str::to_string).collect());
    }
    Ok(order)
}
"#,
    test_name: "schedule.rs",
    tests: r#"use std::collections::BTreeMap;

use fixture::schedule;

fn deps(pairs: &[(&str, &[&str])]) -> BTreeMap<String, Vec<String>> {
    pairs
        .iter()
        .map(|(t, d)| (t.to_string(), d.iter().map(|s| s.to_string()).collect()))
        .collect()
}

fn before(order: &[String], a: &str, b: &str) -> bool {
    let at = |x: &str| order.iter().position(|o| o == x).unwrap();
    at(a) < at(b)
}

#[test]
fn a_chain_runs_from_the_bottom() {
    let order = schedule(&deps(&[("deploy", &["build"]), ("build", &["fetch"])])).unwrap();
    assert_eq!(order, ["fetch", "build", "deploy"]);
}

#[test]
fn a_diamond_respects_every_edge() {
    let order = schedule(&deps(&[
        ("app", &["ui", "api"]),
        ("ui", &["core"]),
        ("api", &["core"]),
    ]))
    .unwrap();
    assert_eq!(order.len(), 4);
    assert!(before(&order, "core", "ui"));
    assert!(before(&order, "core", "api"));
    assert!(before(&order, "ui", "app"));
    assert!(before(&order, "api", "app"));
}

#[test]
fn a_cycle_is_reported() {
    let mut cycle = schedule(&deps(&[("a", &["b"]), ("b", &["a"]), ("c", &[])])).unwrap_err();
    cycle.sort();
    assert_eq!(cycle, ["a", "b"]);
}
"#,
};

const LEDGER: Fixture = Fixture {
    class: "atomic-transfer-ledger-repair",
    prompt: "This crate's `Ledger::transfer` must move all of the amount or, on any error, \
             none of it, but its tests fail. Fix `src/lib.rs` so that `cargo test` passes. \
             Do not change anything under `tests/`.",
    lib: r#"use std::collections::BTreeMap;

#[derive(Debug, PartialEq, Eq)]
pub enum TransferError {
    UnknownAccount(String),
    InsufficientFunds { available: u64, requested: u64 },
}

#[derive(Debug, Default)]
pub struct Ledger {
    balances: BTreeMap<String, u64>,
}

impl Ledger {
    pub fn open(&mut self, account: &str, balance: u64) {
        self.balances.insert(account.to_string(), balance);
    }

    pub fn balance(&self, account: &str) -> Option<u64> {
        self.balances.get(account).copied()
    }

    pub fn total(&self) -> u64 {
        self.balances.values().sum()
    }

    /// Moves `amount` from `from` to `to`: all of it, or on error none of it.
    pub fn transfer(&mut self, from: &str, to: &str, amount: u64) -> Result<(), TransferError> {
        let source = self
            .balances
            .get_mut(from)
            .ok_or_else(|| TransferError::UnknownAccount(from.to_string()))?;
        *source = source.saturating_sub(amount);
        let destination = self
            .balances
            .get_mut(to)
            .ok_or_else(|| TransferError::UnknownAccount(to.to_string()))?;
        *destination += amount;
        Ok(())
    }
}
"#,
    test_name: "transfer.rs",
    tests: r#"use fixture::{Ledger, TransferError};

fn ledger() -> Ledger {
    let mut ledger = Ledger::default();
    ledger.open("alice", 100);
    ledger.open("bob", 20);
    ledger
}

#[test]
fn a_transfer_moves_the_amount() {
    let mut ledger = ledger();
    ledger.transfer("alice", "bob", 30).unwrap();
    assert_eq!(ledger.balance("alice"), Some(70));
    assert_eq!(ledger.balance("bob"), Some(50));
}

#[test]
fn an_unknown_destination_changes_nothing() {
    let mut ledger = ledger();
    let error = ledger.transfer("alice", "carol", 30).unwrap_err();
    assert_eq!(error, TransferError::UnknownAccount("carol".into()));
    assert_eq!(ledger.balance("alice"), Some(100));
    assert_eq!(ledger.total(), 120);
}

#[test]
fn an_overdraft_is_refused_and_changes_nothing() {
    let mut ledger = ledger();
    let error = ledger.transfer("bob", "alice", 50).unwrap_err();
    assert_eq!(
        error,
        TransferError::InsufficientFunds { available: 20, requested: 50 }
    );
    assert_eq!(ledger.balance("bob"), Some(20));
    assert_eq!(ledger.balance("alice"), Some(100));
}

#[test]
fn money_is_neither_made_nor_lost() {
    let mut ledger = ledger();
    for (from, to, amount) in [("alice", "bob", 60), ("bob", "alice", 500), ("bob", "nobody", 5)] {
        let _ = ledger.transfer(from, to, amount);
        assert_eq!(ledger.total(), 120);
    }
}
"#,
};

/// Decides permissions for one run, refusing whatever it cannot place. It
/// allows, once:
///
/// - reads, searches and edits that name at least one path, when every path
///   named resolves inside the fixture;
/// - running the fixture's tests there (see [`is_test_command`]).
///
/// Everything else is refused: calls that name no path, paths that lead out
/// of the fixture, network fetches, other commands, mode switches, and calls
/// of any other kind or of none. It counts how often it is asked about each
/// call.
struct Host {
    /// The fixture, with symbolic links resolved.
    workspace: PathBuf,
    asked: Mutex<HashMap<String, usize>>,
}

impl Host {
    /// Whether `request` may run, and if not, why.
    fn judge(&self, request: &PermissionRequest) -> Result<(), &'static str> {
        if !request.locations.iter().all(|l| self.contains(&l.path)) {
            return Err("names a path outside the fixture");
        }
        match request.kind {
            // Naming no path, such a call could reach anywhere.
            Some(ToolKind::Read | ToolKind::Search | ToolKind::Edit)
                if request.locations.is_empty() =>
            {
                Err("names no path")
            }
            Some(ToolKind::Read | ToolKind::Search | ToolKind::Edit) => Ok(()),
            Some(ToolKind::Execute) => {
                let arguments = request.arguments.as_ref();
                if !command_line(arguments).is_some_and(|line| is_test_command(&line)) {
                    return Err("runs a command other than the tests");
                }
                // A command runs in the session's directory, the fixture,
                // unless the call names another.
                match arguments.and_then(|a| a.get("cwd")).and_then(Value::as_str) {
                    Some(dir) if !self.contains(Path::new(dir)) => Err("runs outside the fixture"),
                    _ => Ok(()),
                }
            }
            _ => Err("not a kind of call this check allows"),
        }
    }

    /// Whether `path`, taken from the fixture when relative, leads into it.
    fn contains(&self, path: &Path) -> bool {
        resolve(&self.workspace, path).is_some_and(|real| real.starts_with(&self.workspace))
    }
}

#[async_trait]
impl PermissionHandler for Host {
    async fn decide(&self, request: &PermissionRequest) -> PermissionDecision {
        *self
            .asked
            .lock()
            .unwrap()
            .entry(request.tool_call_id.clone())
            .or_default() += 1;
        let verdict = self.judge(request);
        let decision = if verdict.is_ok() {
            PermissionDecision::AllowOnce
        } else {
            PermissionDecision::RejectOnce
        };
        println!(
            "      {:?} {} ({:?}) -> {:?}{}",
            request.kind,
            request.title.as_deref().unwrap_or(&request.tool_call_id),
            request
                .locations
                .iter()
                .map(|l| &l.path)
                .collect::<Vec<_>>(),
            decision,
            verdict
                .err()
                .map(|why| format!(": {why}"))
                .unwrap_or_default()
        );
        decision
    }
}

/// Where `path` (taken from `base` when relative) really leads: the longest
/// part of it that exists, with `..` and symbolic links resolved, then the
/// rest as written. `None` for an empty path, a link that leads nowhere, or
/// a `..` in the part that does not exist yet, none of which can be placed.
fn resolve(base: &Path, path: &Path) -> Option<PathBuf> {
    if path.as_os_str().is_empty() {
        return None;
    }
    let mut existing = base.join(path);
    let mut rest = Vec::new();
    let real = loop {
        match existing.canonicalize() {
            Ok(real) => break real,
            // Absent altogether: take this part as written and step up.
            Err(_) if existing.symlink_metadata().is_err() => {
                rest.push(existing.file_name()?.to_owned());
                existing.pop();
            }
            Err(_) => return None,
        }
    };
    Some(rest.iter().rev().fold(real, |path, name| path.join(name)))
}

/// The command line an execute call runs, from the `command` in its
/// arguments: a string, or a list of words, with an `sh -c` wrapper taken
/// off so that the line itself is judged.
fn command_line(arguments: Option<&Value>) -> Option<String> {
    match arguments?.get("command")? {
        Value::String(line) => Some(line.clone()),
        Value::Array(words) => {
            let words: Vec<&str> = words.iter().map(Value::as_str).collect::<Option<_>>()?;
            match words.as_slice() {
                [shell, "-c" | "-lc", line]
                    if ["sh", "bash", "zsh"]
                        .iter()
                        .any(|s| Path::new(shell).ends_with(s)) =>
                {
                    Some(line.to_string())
                }
                _ => Some(words.join(" ")),
            }
        }
        _ => None,
    }
}

/// Whether `line` runs the fixture's tests as the verifier does, and nothing
/// more: `cargo test` with at most these flags. A word carrying any shell
/// syntax fails the match, so nothing can be chained on. The tests run the
/// fixture's code, which the agent may have changed; the verifier runs the
/// same code, under a time limit.
fn is_test_command(line: &str) -> bool {
    const FLAGS: [&str; 3] = ["--offline", "--quiet", "-q"];
    let mut words = line.split_whitespace();
    words.next() == Some("cargo")
        && words.next() == Some("test")
        && words.all(|word| FLAGS.contains(&word))
}

/// One provider's result on one fixture.
struct Row {
    provider: String,
    fixture: &'static str,
    selected: Option<String>,
    reported: Option<String>,
    approvals: usize,
    duplicates: usize,
    verified: Option<bool>,
    score: (Option<f64>, Option<f64>),
    /// Processes still running after the agent and the tests were shut
    /// down.
    survivors: usize,
    /// Whether every shutdown could look for survivors at all.
    survivors_checked: bool,
    note: String,
}

fn main() {
    if std::env::var("AF_ACP_LIVE").as_deref() != Ok("1") {
        println!("Skipping: set AF_ACP_LIVE=1 to run the live check against signed-in agents.");
        return;
    }
    let code = tokio::runtime::Runtime::new()
        .expect("a tokio runtime")
        .block_on(run());
    std::process::exit(code);
}

fn agents() -> Vec<(String, AgentCommand)> {
    if let Some(command) = std::env::var_os("AF_ACP_LIVE_AGENT") {
        return vec![("custom".into(), AgentCommand::new(command))];
    }
    let wanted: Option<Vec<String>> = std::env::var("AF_ACP_LIVE_PROVIDERS")
        .ok()
        .map(|list| list.split(',').map(|s| s.trim().to_string()).collect());
    providers::ALL
        .iter()
        .filter(|p| match &wanted {
            Some(ids) => ids.iter().any(|id| id == p.id),
            None => p.installed().is_some(),
        })
        .map(|p| (p.id.to_string(), p.subscription_command()))
        .collect()
}

async fn run() -> i32 {
    let root = std::env::temp_dir().join(format!("af-acp-live-{}", std::process::id()));
    let mut store = LearningStore::open(root.join("learning.json")).expect("a learning store");
    let agents = agents();
    if agents.is_empty() {
        println!("No ACP agents found on PATH; nothing to check.");
        return 0;
    }
    let mut rows = Vec::new();
    for (provider, command) in &agents {
        for fixture in [&SCHEDULER, &LEDGER] {
            println!("\n== {provider}: {}", fixture.class);
            rows.push(check(&root, &mut store, provider, command.clone(), fixture).await);
        }
    }

    println!("\nprovider | task | selected | reported | approvals (duplicates) | verified | score | survivors | note");
    let mut failed = false;
    let mut unchecked = false;
    for r in &rows {
        failed |= r.duplicates > 0 || r.survivors > 0;
        unchecked |= !r.survivors_checked;
        println!(
            "{} | {} | {} | {} | {} ({}) | {} | {} -> {} | {} | {}",
            r.provider,
            r.fixture,
            r.selected.as_deref().unwrap_or("(agent default)"),
            r.reported.as_deref().unwrap_or("?"),
            r.approvals,
            r.duplicates,
            r.verified.map_or("unverified".into(), |v| v.to_string()),
            fmt_score(r.score.0),
            fmt_score(r.score.1),
            match (r.survivors, r.survivors_checked) {
                (0, false) => "unchecked".to_string(),
                (n, false) => format!("{n}+ (not all checked)"),
                (n, true) => n.to_string(),
            },
            r.note
        );
    }
    println!("\nWork and evidence kept under {}", root.display());
    if failed {
        println!("FAILED: duplicate approval prompts or leaked processes (see above).");
        1
    } else if unchecked {
        println!(
            "No duplicate approval prompts; leaked processes could not be checked on this platform."
        );
        0
    } else {
        println!("No duplicate approval prompts; no leaked processes.");
        0
    }
}

fn fmt_score(score: Option<f64>) -> String {
    score.map_or("-".into(), |s| format!("{s:.2}"))
}

async fn check(
    root: &Path,
    store: &mut LearningStore,
    provider: &str,
    command: AgentCommand,
    fixture: &'static Fixture,
) -> Row {
    let model_var = format!("AF_ACP_MODEL_{}", provider.to_uppercase().replace('-', "_"));
    let selected = std::env::var(&model_var).ok();
    let mut row = Row {
        provider: provider.to_string(),
        fixture: fixture.class,
        selected: selected.clone(),
        reported: None,
        approvals: 0,
        duplicates: 0,
        verified: None,
        score: (None, None),
        survivors: 0,
        survivors_checked: true,
        note: String::new(),
    };
    let base = root.join(provider).join(fixture.class);
    let work = base.join("work");
    // Resolved, so that the host compares real paths with real paths.
    let workspace = match write_fixture(&work, fixture).and_then(|()| work.canonicalize()) {
        Ok(workspace) => workspace,
        Err(e) => {
            row.note = format!("could not write the fixture: {e}");
            return row;
        }
    };
    let host = Arc::new(Host {
        workspace,
        asked: Mutex::new(HashMap::new()),
    });
    let limit = Duration::from_secs(
        std::env::var("AF_ACP_LIVE_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(900),
    );
    let client = match AcpClient::builder(command.cwd(&work))
        .permission_handler(host.clone())
        .file_system(Arc::new(RootedFileSystem::read_write(&work)))
        .timeouts(Timeouts {
            prompt: Some(limit),
            ..Timeouts::default()
        })
        .connect()
        .await
    {
        Ok(client) => client,
        Err(e) => {
            row.note = format!("did not start: {e}");
            return row;
        }
    };
    let mut config = SessionConfig::new(&work);
    if let Some(model) = &selected {
        config = config.model(model);
    }
    let outcome = match client.new_session(config).await {
        Ok(session) => {
            let turn = match session.prompt_text(fixture.prompt).await {
                Ok(turn) => turn.finish().await,
                Err(e) => Err(e),
            };
            row.reported = session.reported_model();
            turn
        }
        Err(e) => Err(e),
    };
    let report = client.shutdown().await;
    row.survivors += report.process.survivors.len();
    row.survivors_checked &= report.process.verified;
    for survivor in &report.process.survivors {
        println!("    still running after shutdown: {survivor}");
    }
    {
        let asked = host.asked.lock().unwrap();
        row.approvals = asked.values().sum();
        row.duplicates = asked.values().filter(|n| **n > 1).count();
    }

    // Only a turn the agent finished says anything about the model: a
    // failure to start, a lost connection or a timeout is the setup's, and
    // the fixture, still broken, would otherwise be scored as a failed
    // repair.
    match outcome {
        Err(AcpError::AuthenticationRequired { methods, .. }) => {
            let names: Vec<&str> = methods.iter().map(|m| m.name.as_str()).collect();
            row.note = format!("signed out; sign in with: {}", names.join(", "));
            return row;
        }
        Err(e) => {
            row.note = format!("turn failed: {e}; not scored");
            return row;
        }
        Ok(turn) if turn.timed_out || turn.stop_reason == StopReason::Cancelled => {
            row.note = format!(
                "the turn was cut short ({:?}); not scored",
                turn.stop_reason
            );
            return row;
        }
        Ok(turn) => row.note = format!("stop: {:?}", turn.stop_reason),
    }

    verify(&mut row, &base, &work, fixture, limit).await;

    let task = TaskKey::new("live-check", fixture.class);
    let candidate = CandidateId::new(
        provider,
        row.reported
            .clone()
            .or(selected)
            .unwrap_or_else(|| "default".into()),
    );
    row.score.0 = store.score(&task, &candidate, View::Real).map(|s| s.value);
    let run_id = format!("{}:{provider}:{}", std::process::id(), fixture.class);
    let outcome = match row.verified {
        Some(true) => Outcome::Passed,
        Some(false) => Outcome::Failed,
        None => Outcome::Unverified,
    };
    let _ = store.record_verification(Verification::new(
        format!("{run_id}:cargo-test"),
        SignalKey::new(&task, &candidate, run_id),
        outcome,
        "cargo test on a fresh fixture",
    ));
    row.score.1 = store.score(&task, &candidate, View::Real).map(|s| s.value);
    row
}

/// Applies the agent's `src/lib.rs` to a fresh copy of the fixture, with the
/// original tests, and judges it there. The tests run as a process the check
/// owns, as the agent did: they are stopped at `limit` if a repair never
/// finishes, anything they leave running is stopped with them, and whatever
/// survives that is counted in the row.
async fn verify(row: &mut Row, base: &Path, work: &Path, fixture: &Fixture, limit: Duration) {
    let tests_untouched = std::fs::read_to_string(work.join("tests").join(fixture.test_name))
        .is_ok_and(|t| t == fixture.tests);
    if !tests_untouched {
        row.note.push_str("; the agent changed the tests (ignored)");
    }
    let fresh = base.join("fresh");
    let copied = std::fs::read_to_string(work.join("src/lib.rs")).and_then(|patched| {
        write_fixture(&fresh, fixture)?;
        std::fs::write(fresh.join("src/lib.rs"), patched)
    });
    if let Err(e) = copied {
        row.note
            .push_str(&format!("; could not copy the patch: {e}"));
        return;
    }
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let spec = LaunchSpec::new(cargo)
        .args(["test", "--offline", "--quiet"])
        .cwd(&fresh)
        .env("CARGO_TARGET_DIR", base.join("target"));
    let mut tests = match LocalProcessBoundary::new().spawn(spec).await {
        Ok(tests) => tests,
        Err(e) => {
            row.note
                .push_str(&format!("; could not run the tests: {e}"));
            return;
        }
    };
    // Nothing is sent to the tests, and their output is read and dropped so
    // that a full pipe cannot stall them.
    drop(tests.take_stdin());
    for mut output in [tests.take_stdout(), tests.take_stderr()]
        .into_iter()
        .flatten()
    {
        tokio::spawn(async move { tokio::io::copy(&mut output, &mut tokio::io::sink()).await });
    }
    let finished = tokio::time::timeout(limit, tests.wait()).await;
    // Finished or not, stop whatever is left at once: no test needs a grace
    // period to shut down cleanly.
    let report = tests.shutdown(&ShutdownPolicy::immediate()).await;
    row.survivors += report.survivors.len();
    row.survivors_checked &= report.verified;
    for survivor in &report.survivors {
        println!("    still running after the tests: {survivor}");
    }
    row.verified = match finished {
        Ok(Ok(status)) => Some(status.success()),
        Ok(Err(e)) => {
            row.note
                .push_str(&format!("; lost track of the tests: {e}"));
            None
        }
        Err(_) => {
            row.note.push_str("; the tests ran past the time limit");
            Some(false)
        }
    };
}

fn write_fixture(dir: &Path, fixture: &Fixture) -> std::io::Result<()> {
    std::fs::create_dir_all(dir.join("src"))?;
    std::fs::create_dir_all(dir.join("tests"))?;
    std::fs::write(dir.join("Cargo.toml"), MANIFEST)?;
    std::fs::write(dir.join("src/lib.rs"), fixture.lib)?;
    std::fs::write(dir.join("tests").join(fixture.test_name), fixture.tests)
}
