//! An [Agent Client Protocol](https://agentclientprotocol.com) client: run a
//! coding task through an agent that is already signed in on the machine
//! (Codex, Claude Code, GitHub Copilot, Gemini, Antigravity), decide its
//! permission requests in the host, and stop everything it started when the
//! work ends.
//!
//! ```no_run
//! use std::path::Path;
//! use std::sync::Arc;
//! use agent_framework_acp::{
//!     providers, schema::ToolKind, AcpClient, PermissionDecision, PermissionFn,
//!     PermissionRequest, SessionConfig,
//! };
//! use futures::StreamExt;
//!
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! let workspace = std::fs::canonicalize("/work/repo")?;
//! let client = AcpClient::builder(providers::CODEX.subscription_command())
//!     .permission_handler(Arc::new(PermissionFn(move |request: PermissionRequest| {
//!         // Allow an edit only when every file it names is in the workspace
//!         // once `..` and symbolic links are resolved; refuse the rest.
//!         let inside = |file: &Path| {
//!             !file.is_symlink()
//!                 && file.parent().and_then(|dir| dir.canonicalize().ok())
//!                     .is_some_and(|dir| dir.starts_with(&workspace))
//!         };
//!         let allowed = request.kind == Some(ToolKind::Edit)
//!             && !request.locations.is_empty()
//!             && request.locations.iter().all(|l| inside(&l.path));
//!         async move {
//!             if allowed { PermissionDecision::AllowOnce } else { PermissionDecision::RejectOnce }
//!         }
//!     })))
//!     .connect()
//!     .await?;
//! let session = client
//!     .new_session(SessionConfig::new("/work/repo").model("gpt-5-codex"))
//!     .await?;
//! let mut turn = session.prompt_text("Fix the failing scheduler test").await?;
//! while let Some(event) = turn.next().await {
//!     println!("{:?}", event.update);
//! }
//! let outcome = turn.finish().await?;
//! let report = client.shutdown().await;
//! assert!(report.is_clean());
//! # let _ = outcome;
//! # Ok(())
//! # }
//! ```
//!
//! # The session contract
//!
//! - **Negotiation.** [`AcpClient::builder`]`.connect()` starts the agent
//!   through an [`ExecutionBoundary`] and sends `initialize` (protocol
//!   version 1). File access is offered
//!   only when the host supplies a [`FileSystemAccess`]; terminals never.
//! - **Sign-in.** The installed provider's sign-in is used. A session the
//!   agent refuses for want of it fails with
//!   [`AcpError::AuthenticationRequired`], listing the agent's methods; the
//!   client never authenticates on its own.
//! - **Models and modes.** Discovered from the session's config options
//!   (category `model` / `mode`), or the older `models` / `modes` fields.
//!   A selection must name a value on offer exactly
//!   ([`AcpError::UnsupportedSelection`] otherwise) and is confirmed
//!   against what the agent then reports ([`AcpError::SelectionNotApplied`]).
//!   An interrupted selection leaves the session refusing prompts.
//! - **Sessions.** `session/new`, `session/load` (history replayed and
//!   marked, its tool calls recorded as finished), `session/resume` and
//!   `session/close`, each only where the agent offers it.
//! - **Turns.** [`AcpSession::prompt`] streams [`SessionEvent`]s until the
//!   agent answers; every update sent before the answer is delivered
//!   first. Cancelling sends `session/cancel` and answers pending
//!   permission requests `cancelled`; dropping a turn cancels it.
//! - **Permissions.** See [`permissions`]: stable call identities, one host
//!   prompt per call, no re-approval of finished calls, grants never
//!   widened.
//! - **Shutdown.** [`AcpClient::shutdown`] closes sessions, closes the
//!   agent's input, drains its last events, gives it a grace period to exit
//!   and run its hooks, then stops whatever is left of its process tree,
//!   including helpers that outlived an acknowledged `session/close`.
//!
//! # Testing without credentials
//!
//! The crate ships `af-acp-fake-agent`, a deterministic ACP agent with
//! scenarios for streaming, permission replay, interrupted model
//! selection, hung shutdown and detached helpers. Build it with
//! `cargo build -p agent-framework-acp --bin af-acp-fake-agent`, or call
//! [`fake_agent::run`] from a binary of your own.

#![cfg_attr(docsrs, feature(doc_cfg))]

mod agent;
mod client;
mod error;
pub mod fake_agent;
pub mod fs;
pub mod permissions;
pub mod providers;
mod rpc;
pub mod schema;
mod session;

pub use agent::{
    format_prompt, record_keys, state_keys, AcpAgent, AcpAgentBuilder, AGENT_PROVIDER_NAME,
};
pub use client::{AcpClient, AcpClientBuilder, AgentCommand, ClientShutdownReport, Timeouts};
pub use error::{AcpError, Result, RpcError, SelectionKind};
pub use fs::{FileSystemAccess, RootedFileSystem};
pub use permissions::{
    AllowOnceAll, DecisionSource, PermissionDecision, PermissionFn, PermissionHandler,
    PermissionRecord, PermissionRequest, RejectAll,
};
pub use session::{
    AcpSession, Catalog, Choice, CloseOutcome, PromptTurn, SelectionStatus, SessionConfig,
    SessionEvent, TurnOutcome,
};

pub use agent_framework_sandbox::{
    ExecutionBoundary, LocalProcessBoundary, ProcessIdentity, ShutdownPolicy, ShutdownReport,
};
