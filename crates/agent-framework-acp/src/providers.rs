//! Launch presets for the subscription coding agents that speak ACP.
//!
//! Each preset is a thin adapter: how to start the provider's ACP agent
//! with the sign-in already installed on the machine, and which environment
//! variables would make it bill elsewhere. Nothing here holds or asks for
//! credentials.
//!
//! | Preset | Starts | Package (fallback through `npx`) |
//! |---|---|---|
//! | [`CODEX`] | `codex-acp` | `@agentclientprotocol/codex-acp` |
//! | [`CLAUDE_CODE`] | `claude-agent-acp` | `@agentclientprotocol/claude-agent-acp` |
//! | [`COPILOT`] | `copilot --acp` | `@github/copilot` |
//! | [`GEMINI`] | `gemini --acp` | `@google/gemini-cli` |
//! | [`ANTIGRAVITY`] | `agy acp` (Gemini and other models via Antigravity) | — |
//!
//! These clients sit beside, and do not replace, the framework's direct
//! clients: `agent-framework-claude`'s `ClaudeAgent` (the Claude CLI's own
//! stream-json protocol) and `agent-framework-github-copilot`'s chat client.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::client::AgentCommand;

/// One provider's ACP agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Provider {
    /// A stable id (`codex`, `claude-code`, ...), for routing and records.
    pub id: &'static str,
    /// A display name.
    pub name: &'static str,
    /// The executable when installed.
    pub binary: &'static str,
    /// Arguments that start its ACP server on stdio.
    pub args: &'static [&'static str],
    /// The npm package to run through `npx` when the executable is not
    /// installed.
    pub npx_package: Option<&'static str>,
    /// Environment variables that switch the agent from the user's
    /// subscription to a paid API, a cloud project or a self-hosted
    /// endpoint. [`Provider::subscription_command`] removes them.
    pub billing_env: &'static [&'static str],
}

/// OpenAI Codex, through the ACP adapter. Signs in with ChatGPT.
pub const CODEX: Provider = Provider {
    id: "codex",
    name: "Codex",
    binary: "codex-acp",
    args: &[],
    npx_package: Some("@agentclientprotocol/codex-acp"),
    billing_env: &["OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"],
};

/// Claude Code, through the Claude Agent ACP adapter. Signs in with a
/// Claude subscription.
pub const CLAUDE_CODE: Provider = Provider {
    id: "claude-code",
    name: "Claude Code",
    binary: "claude-agent-acp",
    args: &[],
    npx_package: Some("@agentclientprotocol/claude-agent-acp"),
    billing_env: &[
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
    ],
};

/// The GitHub Copilot CLI's ACP server. Signs in with GitHub.
///
/// This is Copilot's ACP agent. The separate Copilot SDK *session*
/// protocol is not implemented; see the project's `SCOPE.md`.
pub const COPILOT: Provider = Provider {
    id: "copilot",
    name: "GitHub Copilot",
    binary: "copilot",
    args: &["--acp"],
    npx_package: Some("@github/copilot"),
    billing_env: &[],
};

/// The Gemini CLI's ACP server. Signs in with Google.
pub const GEMINI: Provider = Provider {
    id: "gemini",
    name: "Gemini CLI",
    binary: "gemini",
    args: &["--acp"],
    npx_package: Some("@google/gemini-cli"),
    billing_env: &[
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ],
};

/// Google Antigravity's ACP server (`agy acp`), serving Gemini and the
/// other models Antigravity offers. Signs in with Google (`agy acp
/// --login`).
pub const ANTIGRAVITY: Provider = Provider {
    id: "antigravity",
    name: "Google Antigravity",
    binary: "agy",
    args: &["acp"],
    npx_package: None,
    billing_env: &[
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
    ],
};

/// Every preset.
pub const ALL: [&Provider; 5] = [&CODEX, &CLAUDE_CODE, &COPILOT, &GEMINI, &ANTIGRAVITY];

/// The preset with this id.
pub fn by_id(id: &str) -> Option<&'static Provider> {
    ALL.into_iter().find(|p| p.id == id)
}

impl Provider {
    /// The installed executable, if it is on `PATH`.
    pub fn installed(&self) -> Option<PathBuf> {
        which(self.binary)
    }

    /// Whether the agent can be started here: installed, or runnable
    /// through `npx`.
    pub fn is_available(&self) -> bool {
        self.installed().is_some() || (self.npx_package.is_some() && which("npx").is_some())
    }

    /// The command that starts the agent: the installed executable, else
    /// `npx -y <package>`, else the bare executable name (which fails to
    /// start with a clear error).
    pub fn command(&self) -> AgentCommand {
        if let Some(path) = self.installed() {
            return AgentCommand::new(path).args(self.args.iter().copied());
        }
        if let (Some(package), Some(npx)) = (self.npx_package, which("npx")) {
            return AgentCommand::new(npx)
                .args(["-y", package])
                .args(self.args.iter().copied());
        }
        AgentCommand::new(self.binary).args(self.args.iter().copied())
    }

    /// [`Provider::command`] with [`Provider::billing_env`] removed, so the
    /// agent can only use the signed-in subscription. Provider
    /// configuration files are outside its reach; a subscription-only host
    /// should still check the model the agent reports.
    pub fn subscription_command(&self) -> AgentCommand {
        let mut command = self.command();
        command
            .env_remove
            .extend(self.billing_env.iter().map(OsString::from));
        command
    }
}

fn which(binary: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let suffixes: &[&str] = if cfg!(windows) {
        &[".exe", ".cmd", ".bat", ""]
    } else {
        &[""]
    };
    std::env::split_paths(&path).find_map(|dir| {
        suffixes.iter().find_map(|suffix| {
            let candidate = dir.join(format!("{binary}{suffix}"));
            is_executable(&candidate).then_some(candidate)
        })
    })
}

fn is_executable(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata()
            .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_unique_and_found() {
        for provider in ALL {
            assert_eq!(by_id(provider.id), Some(provider));
        }
        assert!(by_id("nope").is_none());
    }

    #[test]
    fn subscription_commands_strip_billing_variables() {
        let command = CLAUDE_CODE.subscription_command();
        for var in CLAUDE_CODE.billing_env {
            assert!(command.env_remove.contains(&OsString::from(*var)));
        }
        assert!(CODEX.command().env_remove.is_empty());
    }
}
