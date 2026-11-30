//! LocalShellTool end to end against the real platform shell (POSIX only:
//! these run `sh`/`bash`, which every Linux CI image has). No network, no
//! Docker.
#![cfg(unix)]

mod common;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use agent_framework_core::tools::ApprovalMode;
use agent_framework_tools::shell::{
    LocalShellTool, LocalShellToolBuilder, ShellError, ShellExecutor, ShellMode, ShellPolicy,
};
use common::{eventually, process_alive, TempDir};
use serde_json::json;

fn unsafe_builder(mode: ShellMode) -> LocalShellToolBuilder {
    LocalShellTool::builder()
        .mode(mode)
        .approval_mode(ApprovalMode::NeverRequire)
        .acknowledge_unsafe(true)
}

fn stateless() -> LocalShellToolBuilder {
    unsafe_builder(ShellMode::Stateless)
}

fn persistent() -> LocalShellToolBuilder {
    unsafe_builder(ShellMode::Persistent)
}

// ---------------------------------------------------------------- security defaults

#[test]
fn defaults_are_persistent_and_approval_required() {
    let tool = LocalShellTool::builder().build().unwrap();
    assert_eq!(tool.mode(), ShellMode::Persistent);
    assert_eq!(tool.approval_mode(), ApprovalMode::AlwaysRequire);
    assert_eq!(tool.timeout(), Some(Duration::from_secs(30)));
    assert_eq!(tool.max_output_bytes(), 64 * 1024);
    let function = tool.as_function();
    assert_eq!(function.name, "run_shell");
    assert!(function.requires_approval());
    assert!(function.is_executable());
    assert_eq!(function.parameters["required"], json!(["command"]));
}

#[test]
fn disabling_approval_requires_acknowledgement() {
    let err = LocalShellTool::builder()
        .approval_mode(ApprovalMode::NeverRequire)
        .build()
        .unwrap_err();
    assert!(matches!(err, ShellError::Config(_)));
    assert!(err.to_string().contains("acknowledge_unsafe"));
    let tool = LocalShellTool::builder()
        .approval_mode(ApprovalMode::NeverRequire)
        .acknowledge_unsafe(true)
        .build()
        .unwrap();
    assert!(!tool.as_function().requires_approval());
}

#[test]
fn zero_output_limit_is_rejected() {
    assert!(LocalShellTool::builder()
        .max_output_bytes(0)
        .build()
        .is_err());
}

#[test]
fn as_function_with_custom_name_and_description() {
    let tool = LocalShellTool::builder().build().unwrap();
    let function = tool.as_function_with("shell_exec", Some("custom shell"));
    assert_eq!(function.name, "shell_exec");
    assert_eq!(function.description, "custom shell");
    assert!(function.requires_approval());
    let stateless = LocalShellTool::builder()
        .mode(ShellMode::Stateless)
        .build()
        .unwrap();
    assert!(stateless
        .as_function()
        .description
        .contains("fresh subprocess"));
    assert!(tool
        .as_function()
        .description
        .contains("persistent session"));
}

#[test]
fn environment_inherit_merge_and_clean() {
    std::env::set_var("AF_TOOLS_INHERITED", "yes");
    let inherited = stateless().build().unwrap();
    assert!(
        inherited.environment().is_none(),
        "no env given: inherit unchanged"
    );

    let merged = stateless().env("EXTRA", "1").build().unwrap();
    let env = merged.environment().unwrap();
    assert_eq!(env["AF_TOOLS_INHERITED"], "yes");
    assert_eq!(env["EXTRA"], "1");

    let clean = stateless()
        .env("ONLY", "2")
        .clean_env(true)
        .build()
        .unwrap();
    assert_eq!(clean.environment().unwrap().len(), 1);
    assert_eq!(clean.environment().unwrap()["ONLY"], "2");
}

// ---------------------------------------------------------------- stateless

#[tokio::test]
async fn stateless_echo() {
    let tool = stateless().build().unwrap();
    let result = tool.run("echo hello", None).await.unwrap();
    assert_eq!(result.stdout, "hello\n");
    assert_eq!(result.exit_code, 0);
    assert!(!result.timed_out);
    assert!(!result.truncated);
}

#[tokio::test]
async fn stateless_exit_code_and_stderr_propagate() {
    let tool = stateless().build().unwrap();
    let result = tool
        .run("echo oops >&2; sh -c 'exit 7'", None)
        .await
        .unwrap();
    assert_eq!(result.exit_code, 7);
    assert_eq!(result.stderr, "oops\n");
}

#[tokio::test]
async fn stateless_start_and_close_are_noops() {
    let tool = stateless().build().unwrap();
    tool.start().await.unwrap();
    tool.close().await.unwrap();
    assert_eq!(
        tool.run("echo still", None).await.unwrap().stdout,
        "still\n"
    );
}

#[tokio::test]
async fn stateless_runs_in_workdir_with_clean_env() {
    let dir = TempDir::new("stateless-wd");
    let tool = stateless()
        .workdir(dir.path())
        .env("AF_MARKER", "xyz")
        .clean_env(true)
        .build()
        .unwrap();
    let result = tool
        .run("pwd; echo \"$AF_MARKER\"; echo \"${HOME:-unset}\"", None)
        .await
        .unwrap();
    let lines: Vec<&str> = result.stdout.lines().collect();
    assert_eq!(std::fs::canonicalize(lines[0]).unwrap(), dir.path());
    assert_eq!(lines[1], "xyz");
    assert_eq!(
        lines[2], "unset",
        "clean_env must not leak the parent environment"
    );
}

#[tokio::test]
async fn stateless_does_not_keep_state() {
    let tool = stateless().build().unwrap();
    tool.run("export AF_GONE=1; cd /", None).await.unwrap();
    let result = tool.run("echo \"${AF_GONE:-none}\"", None).await.unwrap();
    assert_eq!(result.stdout, "none\n");
}

#[tokio::test]
async fn stateless_timeout_kills_long_command() {
    let tool = stateless()
        .timeout(Some(Duration::from_millis(300)))
        .build()
        .unwrap();
    let started = std::time::Instant::now();
    let result = tool.run("sleep 5", None).await.unwrap();
    assert!(result.timed_out);
    assert!(started.elapsed() < Duration::from_secs(4));
    assert!(result.format_for_model().contains("[command timed out]"));
}

#[tokio::test]
async fn per_call_timeout_overrides_default() {
    let tool = stateless().timeout(None).build().unwrap();
    let result = tool
        .run("sleep 5", Some(Duration::from_millis(200)))
        .await
        .unwrap();
    assert!(result.timed_out);
}

/// The timeout must take the command's children with it, not just the shell.
#[tokio::test]
async fn stateless_timeout_kills_the_process_group() {
    let tool = stateless()
        .timeout(Some(Duration::from_millis(500)))
        .build()
        .unwrap();
    let result = tool.run("sleep 30 & echo $!; wait", None).await.unwrap();
    assert!(result.timed_out);
    let pid: u32 = result.stdout.trim().parse().expect("background pid");
    assert!(
        eventually(|| !process_alive(pid)).await,
        "background child {pid} survived the timeout"
    );
}

/// Dropping the run future (cancellation) must not leak the command.
#[tokio::test]
async fn cancelled_stateless_run_kills_the_process_group() {
    let dir = TempDir::new("cancel");
    let pidfile = dir.path().join("pid");
    let tool = stateless().timeout(None).build().unwrap();
    let command = format!("sleep 30 & echo $! > '{}'; wait", pidfile.display());
    let outcome = tokio::time::timeout(Duration::from_millis(500), tool.run(&command, None)).await;
    assert!(outcome.is_err(), "the run should still have been going");
    let pid: u32 = std::fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        eventually(|| !process_alive(pid)).await,
        "child {pid} survived cancellation"
    );
}

/// A background job left behind by a shell that exited normally must not
/// hold the pipes open (losing the output) or outlive the command.
#[tokio::test]
async fn stateless_background_job_is_killed_and_output_kept() {
    let tool = stateless().timeout(None).build().unwrap();
    let result = tool.run("sleep 30 & echo $!; echo ok", None).await.unwrap();
    assert!(!result.timed_out);
    assert_eq!(result.exit_code, 0);
    let mut lines = result.stdout.lines();
    let pid: u32 = lines.next().expect("pid").trim().parse().unwrap();
    assert_eq!(lines.next(), Some("ok"), "{:?}", result.stdout);
    assert!(
        result.duration < Duration::from_secs(1),
        "waited on the background job: {:?}",
        result.duration
    );
    assert!(
        eventually(|| !process_alive(pid)).await,
        "background job {pid} outlived the command"
    );
}

#[tokio::test]
async fn stateless_output_is_truncated_head_and_tail() {
    let tool = stateless().max_output_bytes(64).build().unwrap();
    let result = tool
        .run(
            "echo START; head -c 100000 /dev/zero | tr '\\0' x; echo; echo END",
            None,
        )
        .await
        .unwrap();
    assert!(result.truncated);
    assert!(result.stdout.starts_with("START"));
    assert!(result.stdout.trim_end().ends_with("END"));
    assert!(result.stdout.contains("[... truncated "));
    assert!(result.stdout.len() < 200);
}

#[tokio::test]
async fn missing_shell_is_an_execution_error() {
    let tool = stateless()
        .shell(["/definitely/not/a/shell"])
        .build()
        .unwrap();
    let err = tool.run("echo hi", None).await.unwrap_err();
    assert!(matches!(err, ShellError::Execution(_)), "{err:?}");
}

/// A shell named by a relative path is resolved against the current
/// directory — which, for a shell tool, is somewhere the model's own
/// commands may be able to write. It is refused rather than run.
#[tokio::test]
async fn a_relative_shell_path_is_refused_rather_than_resolved() {
    for mode in [ShellMode::Stateless, ShellMode::Persistent] {
        let tool = unsafe_builder(mode).shell(["./sh"]).build().unwrap();
        let err = tool.run("echo hi", None).await.unwrap_err();
        assert!(
            matches!(err, ShellError::Config(_)),
            "{mode:?} should refuse a relative shell path: {err:?}"
        );
        assert!(
            err.to_string().contains("fully qualified"),
            "{mode:?}: {err}"
        );
    }
}

/// A bare shell name is resolved on `PATH` and nowhere else, and the run
/// still works: the hardening must not break the ordinary configuration.
#[tokio::test]
async fn a_bare_shell_name_still_runs_resolved_from_path() {
    let tool = stateless().shell(["sh", "-c"]).build().unwrap();
    let result = tool.run("echo resolved", None).await.unwrap();
    assert_eq!(result.stdout.trim(), "resolved");

    // ...but one that is not on PATH is reported as such, rather than being
    // handed to the OS to find somewhere else.
    let tool = stateless()
        .shell(["definitely-not-a-real-binary-af", "-c"])
        .build()
        .unwrap();
    let err = tool.run("echo hi", None).await.unwrap_err();
    assert!(err.to_string().contains("was not found on PATH"), "{err}");
}

// ---------------------------------------------------------------- policy and audit

#[tokio::test]
async fn policy_denies_before_execution() {
    let dir = TempDir::new("policy");
    let marker = dir.path().join("ran");
    let policy = ShellPolicy::new().with_denylist([r"\btouch\b"]).unwrap();
    let tool = stateless().policy(policy).build().unwrap();
    let err = tool
        .run(&format!("touch '{}'", marker.display()), None)
        .await
        .unwrap_err();
    assert!(matches!(err, ShellError::Rejected(_)));
    assert!(err
        .to_string()
        .starts_with("Command rejected by policy: matches denylist pattern"));
    assert!(!marker.exists(), "a denied command must not run");
}

#[tokio::test]
async fn allowlist_narrows_to_approved_commands() {
    let policy = ShellPolicy::new().with_allowlist([r"^echo\b"]).unwrap();
    let tool = stateless().policy(policy).build().unwrap();
    assert_eq!(tool.run("echo ok", None).await.unwrap().stdout, "ok\n");
    assert!(matches!(
        tool.run("ls -la", None).await,
        Err(ShellError::Rejected(_))
    ));
}

#[tokio::test]
async fn empty_command_is_rejected() {
    let tool = stateless().build().unwrap();
    assert!(matches!(
        tool.run("   ", None).await,
        Err(ShellError::Rejected(_))
    ));
}

#[tokio::test]
async fn audit_hook_fires_for_allowed_commands_only() {
    let seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let sink = seen.clone();
    let policy = ShellPolicy::new().with_denylist(["forbidden"]).unwrap();
    let tool = stateless()
        .policy(policy)
        .on_command(move |cmd| sink.lock().unwrap().push(cmd.to_string()))
        .build()
        .unwrap();
    tool.run("echo hi", None).await.unwrap();
    let _ = tool.run("echo forbidden", None).await;
    assert_eq!(*seen.lock().unwrap(), ["echo hi"]);
}

#[tokio::test]
async fn panicking_audit_hook_does_not_stop_the_command() {
    let tool = stateless()
        .on_command(|_| panic!("audit sink down"))
        .build()
        .unwrap();
    assert_eq!(
        tool.run("echo survived", None).await.unwrap().stdout,
        "survived\n"
    );
}

// ---------------------------------------------------------------- the function tool

#[tokio::test]
async fn function_returns_model_text_and_policy_errors() {
    let policy = ShellPolicy::new().with_denylist(["blocked"]).unwrap();
    let tool = stateless().policy(policy).build().unwrap();
    let function = tool.as_function();
    let executor = function.executor.clone().unwrap();

    let ok = executor
        .invoke(json!({"command": "echo hi; echo err >&2; exit 3"}))
        .await
        .unwrap();
    assert_eq!(ok, json!("hi\n\nstderr: err\n\nexit_code: 3"));

    let rejected = executor
        .invoke(json!({"command": "echo blocked"}))
        .await
        .unwrap();
    assert_eq!(
        rejected,
        json!("Command rejected by policy: matches denylist pattern: blocked")
    );

    let bad_args = executor.invoke(json!({"cmd": "echo"})).await.unwrap_err();
    assert!(bad_args.to_string().contains("command"));
}

#[tokio::test]
async fn function_surfaces_execution_failures_as_errors() {
    let tool = stateless()
        .shell(["/definitely/not/a/shell"])
        .build()
        .unwrap();
    let executor = tool.as_function().executor.unwrap();
    assert!(executor
        .invoke(json!({"command": "echo hi"}))
        .await
        .is_err());
}

// ---------------------------------------------------------------- persistent

#[tokio::test]
async fn persistent_preserves_cwd_and_exports_across_calls() {
    let dir = TempDir::new("persist");
    let sub = dir.path().join("sub");
    std::fs::create_dir(&sub).unwrap();
    let tool = persistent()
        .workdir(dir.path())
        .confine_workdir(false)
        .build()
        .unwrap();
    tool.run("export AF_TEST_MARKER=xyz", None).await.unwrap();
    assert_eq!(
        tool.run("echo $AF_TEST_MARKER", None).await.unwrap().stdout,
        "xyz"
    );
    tool.run(&format!("cd '{}'", sub.display()), None)
        .await
        .unwrap();
    let pwd = tool.run("pwd", None).await.unwrap();
    assert_eq!(std::fs::canonicalize(pwd.stdout.trim()).unwrap(), sub);
    tool.close().await.unwrap();
}

#[tokio::test]
async fn persistent_confines_workdir_by_default() {
    let dir = TempDir::new("confine");
    let sub = dir.path().join("sub");
    std::fs::create_dir(&sub).unwrap();
    let tool = persistent().workdir(dir.path()).build().unwrap();
    tool.run(&format!("cd '{}'", sub.display()), None)
        .await
        .unwrap();
    let pwd = tool.run("pwd", None).await.unwrap();
    assert_eq!(
        std::fs::canonicalize(pwd.stdout.trim()).unwrap(),
        dir.path()
    );
    tool.close().await.unwrap();
}

/// A relative workdir is resolved once, at build, so the re-anchor does not
/// look for `repo/repo` from inside `repo`.
#[tokio::test]
async fn persistent_relative_workdir_reanchors_to_the_same_directory() {
    /// Removes the directory it names, relative to the test's cwd.
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    // Relative to the test's cwd, and not resolvable from inside itself.
    let relative =
        std::path::PathBuf::from(format!(".af-tools-relative-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(relative.join("sub")).unwrap();
    let _cleanup = Cleanup(relative.clone());
    let dir = std::fs::canonicalize(&relative).unwrap();
    let tool = persistent().workdir(&relative).build().unwrap();
    let first = tool.run("cd sub; pwd", None).await.unwrap();
    assert_eq!(first.exit_code, 0, "{first:?}");
    assert!(first.stderr.is_empty(), "{first:?}");
    // The shell is now in `sub`; the next call must still land in `dir`.
    let pwd = tool.run("pwd", None).await.unwrap();
    assert_eq!(pwd.exit_code, 0, "{pwd:?}");
    assert!(pwd.stderr.is_empty(), "{pwd:?}");
    assert_eq!(std::fs::canonicalize(pwd.stdout.trim()).unwrap(), dir);
    tool.close().await.unwrap();
}

/// When the re-anchor fails the command does not run in whatever directory
/// the shell was left in, and the session survives.
#[tokio::test]
async fn persistent_failed_reanchor_stops_the_command() {
    let dir = TempDir::new("reanchor-fail");
    let work = dir.path().join("work");
    std::fs::create_dir(&work).unwrap();
    let marker = dir.path().join("marker");
    let tool = persistent().workdir(&work).build().unwrap();
    assert_eq!(tool.run("echo $$", None).await.unwrap().exit_code, 0);
    std::fs::remove_dir(&work).unwrap();
    let result = tool
        .run(&format!("touch '{}'", marker.display()), None)
        .await
        .unwrap();
    assert_ne!(result.exit_code, 0, "{result:?}");
    assert!(!marker.exists(), "command ran after a failed re-anchor");
    std::fs::create_dir(&work).unwrap();
    let after = tool.run("pwd", None).await.unwrap();
    assert_eq!(after.exit_code, 0, "{after:?}");
    assert_eq!(std::fs::canonicalize(after.stdout.trim()).unwrap(), work);
    tool.close().await.unwrap();
}

#[tokio::test]
async fn persistent_reports_exit_codes_and_stderr() {
    let tool = persistent().build().unwrap();
    let failed = tool
        .run("echo out; echo err >&2; (exit 5)", None)
        .await
        .unwrap();
    assert_eq!(failed.exit_code, 5);
    assert_eq!(failed.stdout, "out");
    assert_eq!(failed.stderr, "err\n");
    let ok = tool.run("true", None).await.unwrap();
    assert_eq!(ok.exit_code, 0);
    assert_eq!(ok.stderr, "", "stderr of an earlier command must not leak");
    tool.close().await.unwrap();
}

#[tokio::test]
async fn persistent_set_e_survives_and_does_not_kill_the_session() {
    let tool = persistent().build().unwrap();
    tool.run("set -e", None).await.unwrap();
    let failed = tool.run("false", None).await.unwrap();
    assert_eq!(failed.exit_code, 1);
    // The wrapper turns errexit off around each command and restores it
    // afterwards, so the shell is still there for the next one.
    let next = tool.run("echo alive", None).await.unwrap();
    assert_eq!(next.stdout, "alive");
    tool.close().await.unwrap();
}

#[tokio::test]
async fn concurrent_first_calls_share_one_shell() {
    let tool = persistent().build().unwrap();
    let (a, b) = tokio::join!(tool.run("echo $$", None), tool.run("echo $$", None));
    assert_eq!(
        a.unwrap().stdout,
        b.unwrap().stdout,
        "two shells were spawned"
    );
    tool.close().await.unwrap();
}

#[tokio::test]
async fn sentinel_lookalike_does_not_corrupt_the_session() {
    let tool = persistent().build().unwrap();
    let result = tool
        .run("echo '__AF_END_fakebutscary___1234'", None)
        .await
        .unwrap();
    assert!(result.stdout.contains("__AF_END_fakebutscary__"));
    assert_eq!(result.exit_code, 0);
    let follow = tool.run("echo still-alive", None).await.unwrap();
    assert_eq!(follow.stdout, "still-alive");
    tool.close().await.unwrap();
}

#[tokio::test]
async fn persistent_timeout_returns_and_next_command_works() {
    let tool = persistent()
        .timeout(Some(Duration::from_millis(300)))
        .build()
        .unwrap();
    let result = tool.run("sleep 10", None).await.unwrap();
    assert!(result.timed_out);
    let next = tool.run("echo recovered", None).await.unwrap();
    assert_eq!(next.stdout, "recovered");
    assert!(!next.timed_out);
    tool.close().await.unwrap();
}

/// A command that handles SIGINT lets the wrapper print its sentinel during
/// the grace wait, while a descendant that ignores SIGINT keeps running. The
/// timeout must still take the whole process group down.
#[tokio::test]
async fn persistent_timeout_kills_sigint_ignoring_descendant() {
    let dir = TempDir::new("sigint-ignore");
    let pidfile = dir.path().join("pid");
    let tool = persistent()
        .timeout(Some(Duration::from_millis(500)))
        .build()
        .unwrap();
    let first_shell = tool.run("echo $$", None).await.unwrap().stdout;
    let command = format!(
        "trap ':' INT; (trap '' INT; exec sleep 30) & echo $! > '{}'; wait",
        pidfile.display()
    );
    let result = tool.run(&command, None).await.unwrap();
    assert!(result.timed_out);
    let pid: u32 = std::fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        eventually(|| !process_alive(pid)).await,
        "SIGINT-ignoring child {pid} survived the timeout"
    );
    // The next call runs in a fresh shell.
    let next = tool.run("echo $$", None).await.unwrap();
    assert!(!next.timed_out);
    assert_ne!(next.stdout, first_shell);
    tool.close().await.unwrap();
}

/// Large output is not an error in persistent mode: the command runs to
/// completion and its output is head/tail truncated, as in stateless mode.
#[tokio::test]
async fn persistent_large_output_completes_with_truncated_output() {
    let tool = persistent()
        .max_output_bytes(1024)
        .timeout(Some(Duration::from_secs(20)))
        .build()
        .unwrap();
    // ~200x the limit, well past what used to count as runaway output.
    let result = tool
        .run(
            "echo FIRST; i=0; while [ $i -lt 2000 ]; do printf '%0100d\\n' $i; i=$((i+1)); done; echo LAST; export AF_KEPT=1; exit_code_check() { return 3; }; exit_code_check",
            None,
        )
        .await
        .unwrap();
    assert!(!result.timed_out);
    assert_eq!(result.exit_code, 3, "{result:?}");
    assert!(result.truncated);
    assert!(result.stdout.starts_with("FIRST\n"), "{}", result.stdout);
    assert!(result.stdout.ends_with("\nLAST"), "{}", result.stdout);
    assert!(
        result.stdout.contains("[... truncated "),
        "{}",
        result.stdout
    );
    assert!(result.stdout.len() < 1024 + 64, "{}", result.stdout.len());
    // The same shell carries on: state from the command is still there.
    assert_eq!(tool.run("echo $AF_KEPT", None).await.unwrap().stdout, "1");
    tool.close().await.unwrap();
}

/// A command that never stops printing is ended by the timeout, with
/// bounded output, and the next command still works.
#[tokio::test]
async fn persistent_endless_output_is_bounded_and_ends_at_the_timeout() {
    let tool = persistent()
        .max_output_bytes(1024)
        .timeout(Some(Duration::from_millis(500)))
        .build()
        .unwrap();
    let result = tool.run("yes x", None).await.unwrap();
    assert!(result.timed_out);
    assert!(result.truncated);
    assert!(result.stdout.len() < 1024 + 64, "{}", result.stdout.len());
    assert_eq!(tool.run("echo fresh", None).await.unwrap().stdout, "fresh");
    tool.close().await.unwrap();
}

#[tokio::test]
async fn persistent_close_then_run_starts_a_new_shell() {
    let tool = persistent().build().unwrap();
    let first = tool.run("echo $$", None).await.unwrap().stdout;
    tool.close().await.unwrap();
    tool.close().await.unwrap(); // idempotent
    let second = tool.run("echo $$", None).await.unwrap().stdout;
    assert_ne!(first, second);
    let pid: u32 = first.trim().parse().unwrap();
    assert!(
        eventually(|| !process_alive(pid)).await,
        "old shell {pid} survived close"
    );
    tool.close().await.unwrap();
}

/// The shell exits normally on `close`, but its background jobs are still
/// in its process group and must not outlive the session.
#[tokio::test]
async fn persistent_close_kills_background_jobs() {
    let tool = persistent().build().unwrap();
    let result = tool
        .run("sleep 3600 >/dev/null 2>&1 & echo $!", None)
        .await
        .unwrap();
    let pid: u32 = result.stdout.trim().parse().unwrap();
    assert!(process_alive(pid));
    tool.close().await.unwrap();
    assert!(
        eventually(|| !process_alive(pid)).await,
        "background job {pid} survived close"
    );
}

#[tokio::test]
async fn cancelled_persistent_run_replaces_the_shell() {
    let tool = persistent().timeout(None).build().unwrap();
    let shell_pid = tool.run("echo $$", None).await.unwrap().stdout;
    let outcome =
        tokio::time::timeout(Duration::from_millis(300), tool.run("sleep 30", None)).await;
    assert!(outcome.is_err());
    let next = tool.run("echo $$; echo after", None).await.unwrap();
    assert!(next.stdout.ends_with("after"));
    assert_ne!(next.stdout.lines().next().unwrap(), shell_pid.trim());
    let pid: u32 = shell_pid.trim().parse().unwrap();
    assert!(eventually(|| !process_alive(pid)).await);
    tool.close().await.unwrap();
}

/// Cancelling a persistent run stops the command at once, not only at the
/// next call or when the tool is dropped.
#[tokio::test]
async fn cancelled_persistent_run_kills_the_command_immediately() {
    let dir = TempDir::new("cancel-persistent");
    let pidfile = dir.path().join("pid");
    let tool = persistent()
        .confine_workdir(false)
        .timeout(None)
        .build()
        .unwrap();
    let command = format!("sleep 30 & echo $! > '{}'; wait", pidfile.display());
    let outcome = tokio::time::timeout(Duration::from_millis(500), tool.run(&command, None)).await;
    assert!(outcome.is_err(), "the run should still have been going");
    let pid: u32 = std::fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    // No further call, no close, and the tool is still alive.
    assert!(
        eventually(|| !process_alive(pid)).await,
        "cancelled command {pid} kept running"
    );
    assert_eq!(tool.run("echo next", None).await.unwrap().stdout, "next");
    tool.close().await.unwrap();
}

#[tokio::test]
async fn persistent_env_is_applied() {
    let tool = persistent().env("AF_SEEDED", "seed").build().unwrap();
    assert_eq!(
        tool.run("echo $AF_SEEDED", None).await.unwrap().stdout,
        "seed"
    );
    tool.close().await.unwrap();
}

#[tokio::test]
async fn clones_share_the_persistent_shell() {
    let tool = persistent().confine_workdir(false).build().unwrap();
    let clone = tool.clone();
    tool.run("export AF_SHARED=1", None).await.unwrap();
    assert_eq!(
        clone.run("echo $AF_SHARED", None).await.unwrap().stdout,
        "1"
    );
    tool.close().await.unwrap();
}

/// Write an executable `#!/bin/sh` script called `name` into `dir`.
fn plant_script(dir: &std::path::Path, name: &str, body: &str) {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).unwrap();
}

/// A shell named by bare name is resolved against the `PATH` the *child*
/// will run with. A tool that configures its own `PATH` spawns with exactly
/// that environment, so a shell that exists only there must still be found
/// — in both modes.
#[tokio::test]
async fn a_bare_shell_name_resolves_against_the_configured_path() {
    let dir = TempDir::new("cfg-path");
    let name = format!("af-cfg-shell-{}", std::process::id());
    // A real shell under a name that exists nowhere but `dir`.
    plant_script(dir.path(), &name, r#"exec /bin/sh "$@""#);
    let path = dir.path().to_string_lossy().into_owned();

    for mode in [ShellMode::Stateless, ShellMode::Persistent] {
        let tool = unsafe_builder(mode)
            .shell([name.as_str()])
            .env("PATH", path.as_str())
            .build()
            .unwrap();
        let result = tool
            .run("echo via-configured-path", None)
            .await
            .unwrap_or_else(|e| panic!("{mode:?}: the configured PATH was not searched: {e}"));
        assert_eq!(result.stdout.trim(), "via-configured-path", "{mode:?}");
        tool.close().await.unwrap();
    }
}

/// The worse half of the same mistake: when the name exists on *both* the
/// configured `PATH` and this process's, resolving against the wrong one
/// silently launches a different binary than the one the child's own lookup
/// would have run.
#[tokio::test]
async fn the_configured_path_wins_over_the_host_path_for_the_same_name() {
    let dir = TempDir::new("cfg-path-shadow");
    plant_script(dir.path(), "sh", "echo configured-path-sh");
    let tool = stateless()
        .shell(["sh", "-c"])
        .env("PATH", dir.path().to_string_lossy())
        .build()
        .unwrap();
    let result = tool.run("echo host-path-sh", None).await.unwrap();
    assert_eq!(
        result.stdout.trim(),
        "configured-path-sh",
        "the host's `sh` ran instead of the one on the configured PATH"
    );
}

/// A configured `PATH` gets the same treatment as the host's: an entry that
/// depends on the working directory is never searched, even when it is the
/// only one and the working directory holds a matching executable.
#[tokio::test]
async fn a_relative_entry_on_the_configured_path_is_not_searched() {
    let dir = TempDir::new("cfg-path-relative");
    let name = format!("af-cwd-shell-{}", std::process::id());
    plant_script(dir.path(), &name, r#"exec /bin/sh "$@""#);
    let tool = stateless()
        .shell([name.as_str(), "-c"])
        .workdir(dir.path())
        .env("PATH", ".")
        .build()
        .unwrap();
    let err = tool.run("echo hi", None).await.unwrap_err();
    assert!(err.to_string().contains("was not found on PATH"), "{err}");
}
