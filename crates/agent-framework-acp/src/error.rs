//! Errors from talking to an ACP agent.

use serde_json::Value;

use crate::schema::{error_codes, AuthMethod};

/// A JSON-RPC error object, as sent or received.
#[derive(Debug, Clone, PartialEq)]
pub struct RpcError {
    /// The error code.
    pub code: i64,
    /// The message.
    pub message: String,
    /// Extra data, when sent.
    pub data: Option<Value>,
}

impl RpcError {
    /// An error with a code and message.
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    /// `-32601`: the method is not implemented.
    pub fn method_not_found(method: &str) -> Self {
        Self::new(
            error_codes::METHOD_NOT_FOUND,
            format!("method not found: {method}"),
        )
    }

    /// `-32602`: the parameters were invalid.
    pub fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(error_codes::INVALID_PARAMS, message)
    }

    /// `-32603`: the handler failed.
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(error_codes::INTERNAL_ERROR, message)
    }

    pub(crate) fn to_wire(&self) -> Value {
        let mut error = serde_json::json!({"code": self.code, "message": self.message});
        if let Some(data) = &self.data {
            error["data"] = data.clone();
        }
        error
    }

    pub(crate) fn from_wire(value: &Value) -> Self {
        Self {
            code: value.get("code").and_then(Value::as_i64).unwrap_or(0),
            message: value
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            data: value.get("data").cloned(),
        }
    }
}

impl std::fmt::Display for RpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (code {})", self.message, self.code)
    }
}

/// What a selection was choosing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionKind {
    /// The model.
    Model,
    /// The mode.
    Mode,
}

impl std::fmt::Display for SelectionKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SelectionKind::Model => "model",
            SelectionKind::Mode => "mode",
        })
    }
}

/// Everything that can go wrong talking to an ACP agent.
#[derive(Debug, Clone, thiserror::Error)]
#[non_exhaustive]
pub enum AcpError {
    /// The agent process could not be started.
    #[error("failed to start the agent ({program}): {message}")]
    Spawn {
        /// The program.
        program: String,
        /// Why.
        message: String,
    },
    /// The agent speaks a protocol version this client does not.
    #[error("the agent speaks ACP version {agent}; this client speaks {client}")]
    UnsupportedProtocol {
        /// The agent's version.
        agent: u16,
        /// This client's.
        client: u16,
    },
    /// The agent needs the user to sign in. The installed provider's own
    /// sign-in is expected; the host decides whether to call
    /// [`AcpClient::authenticate`](crate::AcpClient::authenticate) with one of
    /// `methods` or to send the user to sign in themselves.
    #[error("the agent requires authentication: {message}")]
    AuthenticationRequired {
        /// What the agent said.
        message: String,
        /// The sign-in methods it offers.
        methods: Vec<AuthMethod>,
    },
    /// The requested model or mode is not one the agent offers. Nothing was
    /// changed; the agent was not asked to pick something close.
    #[error("the agent does not offer {kind} `{requested}` (offered: {})", if available.is_empty() { "none".to_string() } else { available.join(", ") })]
    UnsupportedSelection {
        /// Model or mode.
        kind: SelectionKind,
        /// What was asked for.
        requested: String,
        /// What the agent offers.
        available: Vec<String>,
    },
    /// The agent accepted a selection but reports something else in effect.
    #[error("asked the agent for {kind} `{requested}` but it reports `{}`", reported.as_deref().unwrap_or("nothing"))]
    SelectionNotApplied {
        /// Model or mode.
        kind: SelectionKind,
        /// What was asked for.
        requested: String,
        /// What the agent reports.
        reported: Option<String>,
    },
    /// A selection was interrupted (the agent failed, timed out or went
    /// away mid-request), so what is in effect is unknown. The session
    /// refuses prompts until a selection succeeds.
    #[error("selecting {kind} `{requested}` was interrupted: {reason}")]
    SelectionInterrupted {
        /// Model or mode.
        kind: SelectionKind,
        /// What was asked for.
        requested: String,
        /// What interrupted it.
        reason: String,
    },
    /// The agent does not offer something this call needs.
    #[error("the agent does not support {0}")]
    CapabilityMissing(&'static str),
    /// A run's messages hold content that cannot be sent in an ACP prompt
    /// (named here). It is refused rather than quietly left out.
    #[error("{0} cannot be sent to the agent in a prompt")]
    UnsupportedPrompt(String),
    /// The agent answered a request with an error.
    #[error("{method} failed: {error}")]
    Rpc {
        /// The method.
        method: String,
        /// The error, boxed to keep `AcpError` small.
        error: Box<RpcError>,
    },
    /// The agent sent something this client cannot read.
    #[error("protocol error: {0}")]
    Protocol(String),
    /// A request took longer than its timeout.
    #[error("{0} timed out")]
    Timeout(String),
    /// The connection closed: the agent exited or its output ended.
    #[error("the agent closed the connection{}", if stderr.is_empty() { String::new() } else { format!(": {stderr}") })]
    ConnectionClosed {
        /// The tail of the agent's standard error.
        stderr: String,
    },
    /// The session already has a prompt turn running.
    #[error("the session already has a prompt turn in progress")]
    TurnInProgress,
    /// The session is already open on this client. Use the handle you
    /// have, or close it before loading or resuming it again. A session
    /// still being closed, or let go of part way through being loaded, is
    /// waited for first, up to [`Timeouts::request`](crate::Timeouts::request);
    /// this is returned if it is still held after that.
    #[error("session {0} is already open on this client")]
    SessionAlreadyOpen(String),
    /// The session has been closed. Its handles can no longer act on it,
    /// even once it is loaded or resumed again: use the new handle.
    #[error("session {0} is closed")]
    SessionClosed(String),
    /// The client has been shut down.
    #[error("the client has been shut down")]
    ShutDown,
}

impl AcpError {
    pub(crate) fn rpc(method: &str, error: RpcError) -> Self {
        AcpError::Rpc {
            method: method.to_string(),
            error: Box::new(error),
        }
    }

    /// The JSON-RPC error, when the agent answered with one.
    pub fn rpc_error(&self) -> Option<&RpcError> {
        match self {
            AcpError::Rpc { error, .. } => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<AcpError> for agent_framework_core::Error {
    fn from(error: AcpError) -> Self {
        use agent_framework_core::Error;
        match error {
            AcpError::AuthenticationRequired { .. } => Error::ServiceInvalidAuth {
                message: error.to_string(),
            },
            AcpError::Spawn { .. }
            | AcpError::UnsupportedProtocol { .. }
            | AcpError::UnsupportedSelection { .. }
            | AcpError::SelectionNotApplied { .. }
            | AcpError::SelectionInterrupted { .. }
            | AcpError::CapabilityMissing(_) => Error::AgentInitialization(error.to_string()),
            AcpError::UnsupportedPrompt(_) => Error::Content(error.to_string()),
            other => Error::AgentExecution(other.to_string()),
        }
    }
}

/// A result with an [`AcpError`].
pub type Result<T, E = AcpError> = std::result::Result<T, E>;
