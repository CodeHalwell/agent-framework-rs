//! Shell discovery: which shell binary runs the commands, and with what flags.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use super::types::ShellError;

/// The environment variable that overrides the default shell when no shell
/// is configured explicitly.
pub const SHELL_ENV_OVERRIDE: &str = "AGENT_FRAMEWORK_SHELL";

/// How the caller named the shell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShellSpec {
    /// A command line, split with POSIX shell-word rules (`"bash --norc"`).
    Line(String),
    /// An argv used verbatim.
    Argv(Vec<String>),
}

impl From<&str> for ShellSpec {
    fn from(value: &str) -> Self {
        ShellSpec::Line(value.to_string())
    }
}

impl From<String> for ShellSpec {
    fn from(value: String) -> Self {
        ShellSpec::Line(value)
    }
}

impl From<Vec<String>> for ShellSpec {
    fn from(value: Vec<String>) -> Self {
        ShellSpec::Argv(value)
    }
}

impl From<Vec<&str>> for ShellSpec {
    fn from(value: Vec<&str>) -> Self {
        ShellSpec::Argv(value.into_iter().map(str::to_string).collect())
    }
}

impl<const N: usize> From<[&str; N]> for ShellSpec {
    fn from(value: [&str; N]) -> Self {
        ShellSpec::Argv(value.iter().map(|s| s.to_string()).collect())
    }
}

fn split_line(line: &str) -> Result<Vec<String>, ShellError> {
    let parts = shlex::split(line)
        .ok_or_else(|| ShellError::Config(format!("cannot parse shell override {line:?}")))?;
    if parts.is_empty() {
        return Err(ShellError::Config(
            "shell override must not be empty".to_string(),
        ));
    }
    Ok(parts)
}

/// Resolve the shell argv.
///
/// Priority: the explicit `shell`, then the [`SHELL_ENV_OVERRIDE`]
/// environment variable, then the platform default (`pwsh` or `powershell`
/// on Windows; `/bin/bash`, `/usr/bin/bash`, `/bin/sh`, `/usr/bin/sh`, then
/// `sh` on `PATH` elsewhere).
///
/// With `interactive` (persistent mode) the argv starts a shell that reads
/// commands from stdin. Without it (stateless mode) the argv ends with `-c`
/// (or `-Command` for PowerShell) so a command string can be appended as one
/// argument; an override that lacks the flag has it added.
pub fn resolve_shell(
    shell: Option<&ShellSpec>,
    interactive: bool,
) -> Result<Vec<String>, ShellError> {
    let finish = |parts: Vec<String>| {
        if interactive {
            parts
        } else {
            ensure_command_flag(parts)
        }
    };
    if let Some(spec) = shell {
        let parts = match spec {
            ShellSpec::Line(line) => split_line(line)?,
            ShellSpec::Argv(argv) if argv.is_empty() => {
                return Err(ShellError::Config(
                    "shell override must not be empty".to_string(),
                ))
            }
            ShellSpec::Argv(argv) => argv.clone(),
        };
        return Ok(finish(parts));
    }

    if let Ok(line) = std::env::var(SHELL_ENV_OVERRIDE) {
        if let Some(parts) = shlex::split(&line).filter(|p| !p.is_empty()) {
            return Ok(finish(parts));
        }
    }

    platform_default(interactive)
}

#[cfg(windows)]
fn platform_default(interactive: bool) -> Result<Vec<String>, ShellError> {
    let binary = which("pwsh").or_else(|| which("powershell")).ok_or_else(|| {
        ShellError::Execution(format!(
            "Neither 'pwsh' nor 'powershell' was found on PATH. Install PowerShell 7+ or set {SHELL_ENV_OVERRIDE}."
        ))
    })?;
    let mut argv = vec![
        binary.to_string_lossy().into_owned(),
        "-NoLogo".into(),
        "-NoProfile".into(),
        "-NonInteractive".into(),
        "-Command".into(),
    ];
    if interactive {
        // A persistent session reads its script from stdin via '-'.
        argv.push("-".into());
    }
    Ok(argv)
}

#[cfg(not(windows))]
fn platform_default(interactive: bool) -> Result<Vec<String>, ShellError> {
    for candidate in ["/bin/bash", "/usr/bin/bash", "/bin/sh", "/usr/bin/sh"] {
        if Path::new(candidate).exists() {
            let mut argv = vec![candidate.to_string()];
            if !interactive {
                argv.push("-c".into());
            } else if candidate.ends_with("bash") {
                argv.extend(["--noprofile".into(), "--norc".into()]);
            }
            return Ok(argv);
        }
    }
    let sh = which("sh").ok_or_else(|| {
        ShellError::Execution(format!(
            "No POSIX shell found on PATH. Set {SHELL_ENV_OVERRIDE} to override."
        ))
    })?;
    let mut argv = vec![sh.to_string_lossy().into_owned()];
    if !interactive {
        argv.push("-c".into());
    }
    Ok(argv)
}

/// Find `name` on `PATH` (with the `PATHEXT` extensions on Windows).
///
/// **Entries that are not absolute are skipped.** An empty `PATH` entry
/// (`/usr/bin::/bin`, or a trailing `:`) means the *current directory* to
/// the usual POSIX lookup rules, and a relative entry such as `.` or `bin`
/// is resolved against it too. Honouring those would reintroduce exactly
/// the current-directory lookup [`resolve_program`] exists to prevent, and
/// would make its guarantee untrue for anyone whose `PATH` happens to
/// carry one, so they are ignored rather than searched.
pub(crate) fn which(name: &str) -> Option<PathBuf> {
    which_on(name, std::env::var_os("PATH").as_deref())
}

/// [`which`] against an explicit `PATH` value rather than this process's.
fn which_on(name: &str, path: Option<&OsStr>) -> Option<PathBuf> {
    which_in(std::env::split_paths(path?), name)
}

/// The `PATH` a child spawned with the tool's environment `env` will see.
///
/// A tool with no configured environment inherits this process's, so the
/// child sees this process's `PATH`. A tool with one runs with *exactly*
/// that map (the spawn clears the inherited environment first), so a `PATH`
/// it sets is the one that counts — and resolving against this process's
/// instead would either miss a shell that exists only there or, worse,
/// launch a different binary of the same name. A configured environment
/// that sets no `PATH` (a `clean_env` one) falls back to this process's:
/// its entries are filtered to absolute directories like any other, so
/// that is a strict, current-directory-free lookup rather than whatever the
/// platform's default search would do. On Windows the key is matched
/// without regard to case, as the OS does.
pub(crate) fn effective_path(env: Option<&HashMap<String, String>>) -> Option<OsString> {
    let configured = env.and_then(|env| {
        env.get("PATH").or_else(|| {
            if cfg!(windows) {
                env.iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("PATH"))
                    .map(|(_, v)| v)
            } else {
                None
            }
        })
    });
    match configured {
        Some(path) => Some(OsString::from(path)),
        None => std::env::var_os("PATH"),
    }
}

/// [`which`] over an explicit entry list, so the entry-skipping rule can be
/// tested without mutating the process's `PATH` or working directory.
fn which_in(entries: impl IntoIterator<Item = PathBuf>, name: &str) -> Option<PathBuf> {
    let exts: Vec<String> = if cfg!(windows) {
        std::env::var("PATHEXT")
            .unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".into())
            .split(';')
            .map(str::to_string)
            .chain(std::iter::once(String::new()))
            .collect()
    } else {
        vec![String::new()]
    };
    for dir in entries {
        // `split_paths` yields an empty path for an empty entry, and
        // `Path::new("").join("sh")` is the cwd-relative `sh`; both are
        // caught by this one check.
        if !dir.is_absolute() {
            continue;
        }
        for ext in &exts {
            let candidate = dir.join(format!("{name}{ext}"));
            if is_executable(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

/// Resolve an external program to an absolute path, searching `PATH` only.
///
/// A bare name is **never** handed to the OS to resolve at spawn time.
/// `CreateProcess` on Windows searches the launching application's
/// directory and the *current directory* before `PATH`, so an executable
/// dropped into the working directory would run in place of the real one —
/// and a shell tool's working directory is somewhere a model's own commands
/// may be able to write. `execvp` on Unix searches `PATH` only, so this
/// closes a Windows-only hole, but it is resolved the same way everywhere
/// so the behaviour does not differ by platform.
///
/// A value that names a path (anything containing a separator) must be
/// **fully qualified**: a relative path like `./docker` is interpreted
/// against the current directory, which is the case being closed, so it is
/// rejected rather than silently resolved.
pub(crate) fn resolve_program(configured: &str) -> Result<PathBuf, ShellError> {
    resolve_program_on(configured, std::env::var_os("PATH").as_deref())
}

/// [`resolve_program`] against an explicit `PATH` — the child's
/// [`effective_path`] — rather than this process's. Every rule is the same:
/// a path must be fully qualified, and only absolute `PATH` entries are
/// searched.
pub(crate) fn resolve_program_on(
    configured: &str,
    path_var: Option<&OsStr>,
) -> Result<PathBuf, ShellError> {
    let name = configured.trim();
    if name.is_empty() {
        return Err(ShellError::Config(
            "the program to run must not be empty".to_string(),
        ));
    }
    let path = Path::new(name);
    let names_a_path = path.components().count() > 1;
    if names_a_path {
        if !path.is_absolute() {
            return Err(ShellError::Config(format!(
                "{name:?} must be a fully qualified path: a relative path is resolved against \
                 the current directory, so it cannot be trusted to name the intended program"
            )));
        }
        if !is_executable(path) {
            return Err(ShellError::Execution(format!(
                "{name:?} is not an executable file"
            )));
        }
        return Ok(path.to_path_buf());
    }
    which_on(name, path_var).ok_or_else(|| {
        ShellError::Execution(format!(
            "{name:?} was not found on PATH (it is resolved on PATH only, never from the \
             current directory)"
        ))
    })
}

/// Whether `argv[0]` names PowerShell.
pub fn is_powershell(argv: &[String]) -> bool {
    let Some(first) = argv.first() else {
        return false;
    };
    // Split on both separators so a Windows path is recognised on any host.
    let name = first
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(first)
        .to_ascii_lowercase();
    matches!(
        name.as_str(),
        "pwsh" | "pwsh.exe" | "powershell" | "powershell.exe"
    )
}

/// Make sure a stateless argv ends with the flag that takes a command
/// string. Without it a POSIX shell would read the command as a script path.
pub(crate) fn ensure_command_flag(mut argv: Vec<String>) -> Vec<String> {
    let Some(last) = argv.last().map(|s| s.to_ascii_lowercase()) else {
        return argv;
    };
    if is_powershell(&argv) {
        if last != "-command" && last != "-c" {
            argv.push("-Command".into());
        }
    } else if last != "-c" {
        argv.push("-c".into());
    }
    argv
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn empty_string_override_rejected() {
        let err = resolve_shell(Some(&"".into()), true).unwrap_err();
        assert!(err.to_string().contains("must not be empty"));
    }

    #[test]
    fn whitespace_string_override_rejected() {
        let err = resolve_shell(Some(&"   ".into()), false).unwrap_err();
        assert!(err.to_string().contains("must not be empty"));
    }

    #[test]
    fn empty_argv_override_rejected() {
        let err = resolve_shell(Some(&ShellSpec::Argv(vec![])), true).unwrap_err();
        assert!(err.to_string().contains("must not be empty"));
    }

    #[test]
    fn unbalanced_quotes_rejected() {
        assert!(resolve_shell(Some(&"bash '-c".into()), true).is_err());
    }

    #[test]
    fn stateless_appends_dash_c_for_posix_shell_without_flag() {
        assert_eq!(
            resolve_shell(Some(&"/bin/bash".into()), false).unwrap(),
            s(&["/bin/bash", "-c"])
        );
    }

    #[test]
    fn stateless_appends_command_for_pwsh_without_flag() {
        let argv = resolve_shell(Some(&"/usr/bin/pwsh -NoProfile".into()), false).unwrap();
        assert_eq!(argv, s(&["/usr/bin/pwsh", "-NoProfile", "-Command"]));
    }

    #[test]
    fn stateless_preserves_existing_dash_c_flag() {
        assert_eq!(
            resolve_shell(Some(&"/bin/bash -c".into()), false).unwrap(),
            s(&["/bin/bash", "-c"])
        );
    }

    #[test]
    fn stateless_preserves_existing_pwsh_command_flag() {
        let argv = resolve_shell(Some(&"pwsh -NoProfile -Command".into()), false).unwrap();
        assert_eq!(argv.iter().filter(|a| *a == "-Command").count(), 1);
        assert_eq!(argv.last().unwrap(), "-Command");
    }

    #[test]
    fn interactive_does_not_append_command_flag() {
        let argv = resolve_shell(Some(&"/bin/bash --noprofile".into()), true).unwrap();
        assert_eq!(argv, s(&["/bin/bash", "--noprofile"]));
    }

    #[test]
    fn argv_override_is_used_verbatim() {
        let argv = resolve_shell(Some(&["my shell", "--flag"].into()), true).unwrap();
        assert_eq!(argv, s(&["my shell", "--flag"]));
    }

    #[test]
    fn is_powershell_and_command_flag_helpers() {
        assert!(!is_powershell(&[]));
        assert!(ensure_command_flag(vec![]).is_empty());
        assert!(is_powershell(&s(&[
            "C:\\Program Files\\PowerShell\\7\\pwsh.exe"
        ])));
        assert!(is_powershell(&s(&["/usr/bin/PWSH"])));
        assert!(!is_powershell(&s(&["/bin/bash"])));
    }

    #[cfg(unix)]
    #[test]
    fn posix_default_ends_with_dash_c_when_stateless() {
        // Only meaningful when no override is set in the test environment.
        if std::env::var_os(SHELL_ENV_OVERRIDE).is_some() {
            return;
        }
        let argv = resolve_shell(None, false).unwrap();
        assert_eq!(argv.last().unwrap(), "-c");
        let interactive = resolve_shell(None, true).unwrap();
        assert!(!interactive.contains(&"-c".to_string()));
    }

    #[cfg(unix)]
    #[test]
    fn which_finds_sh() {
        assert!(which("sh").is_some());
        assert!(which("definitely-not-a-real-binary-af").is_none());
    }

    #[test]
    fn effective_path_is_the_configured_one_when_set_else_the_hosts() {
        let host = std::env::var_os("PATH");
        assert_eq!(effective_path(None), host, "no configured environment");

        let mut env = HashMap::new();
        env.insert("HOME".to_string(), "/tmp".to_string());
        assert_eq!(
            effective_path(Some(&env)),
            host,
            "a configured environment that sets no PATH falls back to the host's"
        );

        env.insert("PATH".to_string(), "/opt/custom/bin".to_string());
        assert_eq!(
            effective_path(Some(&env)),
            Some(OsString::from("/opt/custom/bin"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolve_program_on_searches_only_the_given_path() {
        // `sh` is on every Unix host PATH, but not on this one.
        let err = resolve_program_on("sh", Some(OsStr::new("/definitely/not/a/dir"))).unwrap_err();
        assert!(err.to_string().contains("was not found on PATH"), "{err}");
        assert!(
            resolve_program_on("sh", None).is_err(),
            "no PATH, nothing found"
        );
        // A fully qualified path does not consult PATH at all.
        let sh = resolve_program("sh").unwrap();
        assert_eq!(resolve_program_on(&sh.to_string_lossy(), None).unwrap(), sh);
    }

    #[test]
    fn resolve_program_rejects_an_empty_name() {
        for name in ["", "   "] {
            let err = resolve_program(name).unwrap_err();
            assert!(err.to_string().contains("must not be empty"), "{err}");
        }
    }

    /// The property this exists for: a program named by a *relative* path
    /// is resolved against the current directory, which is somewhere a
    /// shell tool's own commands may be able to write. It is refused rather
    /// than resolved.
    #[test]
    fn resolve_program_refuses_a_relative_path() {
        // Each of these is recognised as naming a *path* — a leading `.` is
        // kept as a `CurDir` component rather than normalized away — so each
        // is refused for not being fully qualified, not merely missed on
        // `PATH`. Asserting the specific message is the point: were the
        // path-detection to regress, these would fall through to the `PATH`
        // lookup and a laxer assertion would not notice.
        for name in ["./docker", "../docker", "bin/docker", "a/b/c"] {
            let err = resolve_program(name).unwrap_err();
            let text = err.to_string();
            assert!(text.contains("fully qualified"), "{name}: {text}");
        }

        // A Windows-style relative path is only a path on Windows; on Unix a
        // backslash is an ordinary filename character, so it is a bare name
        // there. It must not resolve either way.
        let err = resolve_program(r".\docker.exe").unwrap_err();
        let text = err.to_string();
        if cfg!(windows) {
            assert!(text.contains("fully qualified"), "{text}");
        } else {
            assert!(text.contains("was not found on PATH"), "{text}");
        }
    }

    #[test]
    fn resolve_program_refuses_a_bare_name_that_is_not_on_path() {
        let err = resolve_program("definitely-not-a-real-binary-af").unwrap_err();
        assert!(
            err.to_string().contains("was not found on PATH"),
            "the error should say PATH is the only place looked: {err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolve_program_resolves_a_bare_name_to_an_absolute_path() {
        let resolved = resolve_program("sh").unwrap();
        assert!(
            resolved.is_absolute(),
            "a bare name must become an absolute path so the OS does not re-resolve it: {resolved:?}"
        );
        assert!(is_executable(&resolved));
    }

    /// An empty `PATH` entry means the current directory, and a relative
    /// one is resolved against it; neither is searched. Exercised through
    /// the `which_in` seam so the test neither mutates `PATH` nor changes
    /// the process working directory — both are process-global, and this
    /// binary runs its tests in parallel.
    #[cfg(unix)]
    #[test]
    fn which_skips_path_entries_that_depend_on_the_current_directory() {
        let dir = std::env::temp_dir().join(format!(
            "af_which_entries_{}_{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let name = "af-path-entry-probe";
        let planted = dir.join(name);
        std::fs::write(&planted, "#!/bin/sh\nexit 0\n").unwrap();
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&planted).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&planted, perms).unwrap();
        }

        // A fully qualified entry finds it.
        assert_eq!(
            which_in([dir.clone()], name).as_deref(),
            Some(planted.as_path())
        );

        // Every cwd-dependent entry form is skipped, even when it is the
        // only entry and even alongside the real one.
        for entry in ["", ".", "..", "relative/bin"] {
            assert!(
                which_in([PathBuf::from(entry)], name).is_none(),
                "a {entry:?} PATH entry must not be searched"
            );
        }
        assert_eq!(
            which_in([PathBuf::from(""), PathBuf::from("."), dir.clone()], name).as_deref(),
            Some(planted.as_path()),
            "skipping an unusable entry must not stop the search"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn resolve_program_accepts_a_fully_qualified_executable_and_rejects_a_non_executable() {
        let sh = resolve_program("sh").unwrap();
        assert_eq!(
            resolve_program(&sh.to_string_lossy()).unwrap(),
            sh,
            "an absolute path to a real executable is used as given"
        );

        let err = resolve_program("/etc/hostname").unwrap_err();
        assert!(err.to_string().contains("not an executable file"), "{err}");
        let err = resolve_program("/definitely/not/here/docker").unwrap_err();
        assert!(err.to_string().contains("not an executable file"), "{err}");
    }
}
