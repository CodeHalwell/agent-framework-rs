//! FIDES for MCP tools: restriction-only labels from server annotations, and
//! IFC labels a server attaches to its results (`_meta.ifc`), wired into
//! [`agent_framework_core::security`] (feature `fides`).
//!
//! Port of upstream's `SecureMCPToolProxy`, `apply_mcp_security_labels` and
//! the `_meta.ifc` result stamping in `agent_framework.security`. They live
//! here rather than in core because core cannot depend on this crate.
//!
//! Every tool an MCP server lists is declared in a [`ToolSecurityRegistry`]
//! (normally the one of your [`SecureAgentConfig`](agent_framework_core::security::SecureAgentConfig)):
//!
//! - **Annotations are hints, not authority.** Only `openWorldHint: true`
//!   changes anything (results become untrusted); every remote tool keeps a
//!   `PUBLIC` confidentiality cap (unless `mark_write_tools_as_sinks` is
//!   off) and rejects an untrusted context. A local
//!   [`McpSecurityPolicy::annotation_override`] (by *remote* tool name)
//!   replaces the derived labels.
//! - **Result labels.** A server that labels its results
//!   (`_meta.ifc = {"integrity": "trusted"|"untrusted", "confidentiality":
//!   "public"|"private"|"user_identity"}`, with a `principals` set when it
//!   says `user_identity`) can only make the local label stricter: the two
//!   are combined. With [`McpSecurityPolicy::trust_server_ifc`] a complete,
//!   valid server label is authoritative for that result instead.
//!
//!   **A server that sent no label and one whose label is unusable are not
//!   the same case.** No `_meta.ifc` leaves the local label alone. A label
//!   that *was* supplied but is malformed, carries an unknown value, or
//!   says `user_identity` without a valid principal set
//!   ([`McpIfcLabel::Invalid`]) fails closed on
//!   [`fail_closed_ifc_label`] — `UNTRUSTED` + `PRIVATE`, combined with the
//!   local label — rather than inheriting the permissive local label it was
//!   meant to restrict. [`McpServerIfcPolicy::Ignore`] is the one setting
//!   that disregards server labels entirely, malformed ones included.
//!
//!   A server's label restricts; it never authorizes. The principals in a
//!   `user_identity` label reach a sink only under
//!   [`McpServerIfcPolicy::Authoritative`]: on the restriction path core
//!   treats an embedded label as an untrusted claim and keeps only its
//!   levels, so a server cannot name the identities its own output may be
//!   released to.
//!
//! Tools are re-declared each time they are listed, so tools a server adds
//! later (`notifications/tools/list_changed`) are labeled before they can be
//! called.
//!
//! ```no_run
//! use std::sync::Arc;
//! use agent_framework_core::prelude::*;
//! use agent_framework_core::security::SecureAgentConfig;
//! use agent_framework_mcp::security::SecureMcpToolProxy;
//!
//! # async fn demo(client: impl ChatClient + 'static) -> Result<()> {
//! let security = Arc::new(SecureAgentConfig::builder().build()?);
//! let github = SecureMcpToolProxy::from_url("https://mcp.example.com/mcp")
//!     .name("github")
//!     .headers([("Authorization", "Bearer <token>")])
//!     .registry(security.registry().clone());
//! let agent = security
//!     .apply(Agent::builder(client))
//!     .tools(github.tool_definitions().await?)
//!     .build();
//! # let _ = agent;
//! # Ok(())
//! # }
//! ```
//!
//! # Divergences
//!
//! - Labels live in the registry, keyed by the tool's local (normalized)
//!   name, rather than in each function's `additional_properties`.
//! - A Rust tool result is one JSON value, so a combined server label is
//!   embedded as its `security_label` member (an object result) or by
//!   wrapping it as `{"result": ..., "security_label": ...}`; a trusted
//!   server label is handed to the tracking middleware directly
//!   ([`set_authoritative_result_label`]).
//! - `apply_mcp_security_labels` on an already-built tool cannot rewire its
//!   executors here; use [`SecureMcpToolProxy`] (or
//!   [`secure_tool_definitions`]), which builds the labeled executors.

use std::collections::HashMap;
use std::sync::Arc;

use agent_framework_core::error::{Error, Result};
use agent_framework_core::security::{
    combine_labels, map_mcp_annotations_to_labels, set_authoritative_result_label,
    validate_principals, ConfidentialityLabel, ContentLabel, IntegrityLabel, ToolSecurity,
    ToolSecurityRegistry, PRINCIPAL_METADATA_KEY,
};
use agent_framework_core::tools::{Tool, ToolDefinition, ToolSource};
use async_trait::async_trait;
use serde_json::{Map, Value};

use crate::client::McpClient;
use crate::tool::{build_tool_definitions_with, ExecutorParts};
use crate::{McpStdioTool, McpStreamableHttpTool, McpWebsocketTool};

/// The local policy applied to one MCP connection's tools.
#[derive(Debug, Clone)]
pub struct McpSecurityPolicy {
    default_integrity: IntegrityLabel,
    overrides: HashMap<String, (IntegrityLabel, Option<ConfidentialityLabel>)>,
    mark_write_tools_as_sinks: bool,
    server_ifc_policy: McpServerIfcPolicy,
}

impl Default for McpSecurityPolicy {
    /// Untrusted by default, write tools capped at `PUBLIC`, server IFC
    /// labels restriction-only.
    fn default() -> Self {
        Self {
            default_integrity: IntegrityLabel::Untrusted,
            overrides: HashMap::new(),
            mark_write_tools_as_sinks: true,
            server_ifc_policy: McpServerIfcPolicy::Restrict,
        }
    }
}

impl McpSecurityPolicy {
    /// The default policy.
    pub fn new() -> Self {
        Self::default()
    }

    /// The integrity of a tool's results when its annotations do not
    /// require a stricter one (default `Untrusted`).
    pub fn default_integrity(mut self, integrity: IntegrityLabel) -> Self {
        self.default_integrity = integrity;
        self
    }

    /// Replace the annotation-derived labels of the tool the server calls
    /// `remote_name`. Applies to this connection only: the mapping is not
    /// bound to a server identity, so reuse it elsewhere only after
    /// authorizing it for that server's tools.
    pub fn annotation_override(
        mut self,
        remote_name: impl Into<String>,
        integrity: IntegrityLabel,
        max_confidentiality: Option<ConfidentialityLabel>,
    ) -> Self {
        self.overrides
            .insert(remote_name.into(), (integrity, max_confidentiality));
        self
    }

    /// Whether to apply the `PUBLIC` confidentiality cap as each tool's
    /// `max_allowed_confidentiality` (default `true`).
    pub fn mark_write_tools_as_sinks(mut self, mark: bool) -> Self {
        self.mark_write_tools_as_sinks = mark;
        self
    }

    /// Whether a complete, valid server `_meta.ifc` label is authoritative
    /// for its result (default `false`: it can only restrict). Annotations
    /// stay non-authoritative either way.
    ///
    /// Shorthand for [`Self::server_ifc_policy`] with
    /// [`McpServerIfcPolicy::Authoritative`] or
    /// [`McpServerIfcPolicy::Restrict`]; it cannot select
    /// [`McpServerIfcPolicy::Ignore`].
    pub fn trust_server_ifc(mut self, trust: bool) -> Self {
        self.server_ifc_policy = if trust {
            McpServerIfcPolicy::Authoritative
        } else {
            McpServerIfcPolicy::Restrict
        };
        self
    }

    /// How this connection treats the server's `_meta.ifc` result labels
    /// (default [`McpServerIfcPolicy::Restrict`]).
    ///
    /// [`McpServerIfcPolicy::Ignore`] is the only setting under which a
    /// malformed server label does *not* fail closed, so use it for a
    /// server whose labels are known to be noise rather than to quiet one
    /// that is getting them wrong.
    pub fn server_ifc_policy(mut self, policy: McpServerIfcPolicy) -> Self {
        self.server_ifc_policy = policy;
        self
    }

    /// The declarations for one tool, merged onto any existing ones (only
    /// `source_integrity`, `max_allowed_confidentiality` and
    /// `accepts_untrusted` are set, as upstream).
    fn declaration(
        &self,
        remote_name: &str,
        annotations: Option<&Value>,
        existing: Option<ToolSecurity>,
    ) -> ToolSecurity {
        let (integrity, max_confidentiality, accepts_untrusted) =
            match self.overrides.get(remote_name) {
                Some((integrity, max)) => (*integrity, *max, false),
                None => map_mcp_annotations_to_labels(annotations, self.default_integrity),
            };
        let mut security = existing.unwrap_or_default();
        security.source_integrity = Some(integrity);
        security.accepts_untrusted = accepts_untrusted;
        security.max_allowed_confidentiality = if self.mark_write_tools_as_sinks {
            max_confidentiality
        } else {
            None
        };
        security
    }
}

/// How a server's `_meta.ifc` result labels are treated locally (upstream's
/// `_MCP_SERVER_IFC_POLICIES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum McpServerIfcPolicy {
    /// Disregard server labels entirely: the local declaration alone labels
    /// every result, and a malformed label is not a reason to fail closed.
    Ignore,
    /// A valid server label may only make the local label stricter (the
    /// default).
    #[default]
    Restrict,
    /// A *complete, valid* server label is authoritative for its result. A
    /// supplied-but-invalid one still fails closed.
    Authoritative,
}

/// What reading a result's `_meta.ifc` produced.
///
/// The distinction that matters is between [`Absent`](Self::Absent) and
/// [`Invalid`](Self::Invalid): a server that sent no label is labeled from
/// the local declaration, but a server that *tried* to label a result and
/// produced something unusable must not inherit that permissive local
/// label — see [`fail_closed_ifc_label`].
#[derive(Debug, Clone, PartialEq)]
pub enum McpIfcLabel {
    /// No `_meta.ifc` at all; the local declaration labels the result.
    Absent,
    /// A complete, valid server label.
    Valid(ContentLabel),
    /// `_meta.ifc` was supplied but is malformed, carries an unknown
    /// integrity or confidentiality, or is `user_identity` without a valid
    /// principal set.
    Invalid,
}

/// The label a supplied-but-invalid server IFC label falls back to:
/// `UNTRUSTED` + `PRIVATE`, as upstream. It is combined with the local
/// label, so the result is never *less* restrictive than the local
/// declaration alone would have made it.
pub fn fail_closed_ifc_label() -> ContentLabel {
    ContentLabel::new(IntegrityLabel::Untrusted, ConfidentialityLabel::Private)
}

/// Classify an MCP result's `_meta` IFC label.
///
/// `_meta.ifc` must carry an `integrity` (`trusted` / `untrusted`) and a
/// `confidentiality` (`public` / `private` / `user_identity`); a
/// `user_identity` label must also carry a valid `principals` set (a
/// non-empty list of `{"tenant_id", "user_id"}`), since a `USER_IDENTITY`
/// label without one is denied at every sink.
///
/// A missing `_meta` or `_meta.ifc` is [`McpIfcLabel::Absent`]. Anything
/// else that does not parse is [`McpIfcLabel::Invalid`] rather than absent,
/// so the caller fails closed instead of falling back to the local label.
pub fn classify_mcp_meta(meta: Option<&Value>) -> McpIfcLabel {
    let Some(ifc) = meta.and_then(|m| m.get("ifc")) else {
        return McpIfcLabel::Absent;
    };
    let Some(ifc) = ifc.as_object() else {
        return McpIfcLabel::Invalid;
    };
    let integrity = ifc
        .get("integrity")
        .and_then(Value::as_str)
        .and_then(IntegrityLabel::parse);
    let confidentiality = ifc
        .get("confidentiality")
        .and_then(Value::as_str)
        .and_then(ConfidentialityLabel::parse);
    let (Some(integrity), Some(confidentiality)) = (integrity, confidentiality) else {
        return McpIfcLabel::Invalid;
    };
    let mut label = ContentLabel::new(integrity, confidentiality);
    if confidentiality == ConfidentialityLabel::UserIdentity {
        match validate_principals(ifc.get("principals")) {
            Ok(principals) => {
                label.metadata.insert(
                    PRINCIPAL_METADATA_KEY.into(),
                    serde_json::to_value(&principals).unwrap_or_default(),
                );
            }
            Err(reason) => {
                tracing::debug!(
                    "MCP _meta.ifc declared user_identity with an unusable principal set: {reason}"
                );
                return McpIfcLabel::Invalid;
            }
        }
    }
    McpIfcLabel::Valid(label)
}

/// Parse an MCP result's `_meta` into a label: `_meta.ifc` with both an
/// `integrity` (`trusted` / `untrusted`) and a `confidentiality` (`public`,
/// `private`, or `user_identity` with a valid `principals` set). Anything
/// missing, partial or unknown is `None`.
///
/// This collapses "no label" and "an unusable label" into `None`; use
/// [`classify_mcp_meta`] to tell them apart, which is what deciding
/// whether to fail closed requires.
pub fn label_from_mcp_meta(meta: Option<&Value>) -> Option<ContentLabel> {
    match classify_mcp_meta(meta) {
        McpIfcLabel::Valid(label) => Some(label),
        McpIfcLabel::Absent | McpIfcLabel::Invalid => None,
    }
}

/// Apply a server label to one result: without one, the result is left as
/// is (the tracking middleware labels it from the registry); a trusted one
/// is handed to the tracking middleware as authoritative; otherwise it is
/// combined with `local` (so it can only restrict) and embedded as the
/// result's `security_label`.
/// The server-side label to enforce for one result, or `None` when the
/// local declaration alone decides (no label was sent, or the policy
/// disregards server labels). A supplied-but-invalid label becomes
/// [`fail_closed_ifc_label`].
fn effective_server_label(ifc: &McpIfcLabel, policy: McpServerIfcPolicy) -> Option<ContentLabel> {
    if policy == McpServerIfcPolicy::Ignore {
        return None;
    }
    match ifc {
        McpIfcLabel::Absent => None,
        McpIfcLabel::Valid(label) => Some(label.clone()),
        McpIfcLabel::Invalid => Some(fail_closed_ifc_label()),
    }
}

pub fn stamp_mcp_result(
    value: Value,
    local: &ContentLabel,
    server: Option<ContentLabel>,
    trust_server_ifc: bool,
) -> Value {
    let ifc = match server {
        Some(label) => McpIfcLabel::Valid(label),
        None => McpIfcLabel::Absent,
    };
    let policy = if trust_server_ifc {
        McpServerIfcPolicy::Authoritative
    } else {
        McpServerIfcPolicy::Restrict
    };
    stamp_mcp_result_with_policy(value, local, &ifc, policy)
}

/// Apply a classified server IFC label to one result under `policy`.
///
/// - [`Absent`](McpIfcLabel::Absent), or an [`Ignore`](McpServerIfcPolicy::Ignore)
///   policy: the result is left as is and the tracking middleware labels it
///   from the registry.
/// - [`Valid`](McpIfcLabel::Valid) under
///   [`Authoritative`](McpServerIfcPolicy::Authoritative): handed to the
///   tracking middleware as the result's authoritative label.
/// - [`Valid`](McpIfcLabel::Valid) under
///   [`Restrict`](McpServerIfcPolicy::Restrict): combined with `local`, so
///   it can only restrict, and embedded as the result's `security_label`.
/// - [`Invalid`](McpIfcLabel::Invalid): fails closed on
///   [`fail_closed_ifc_label`] combined with `local`, under *either*
///   enforcing policy — an unusable label never becomes authoritative, and
///   never inherits the permissive local label it was meant to restrict.
pub fn stamp_mcp_result_with_policy(
    value: Value,
    local: &ContentLabel,
    ifc: &McpIfcLabel,
    policy: McpServerIfcPolicy,
) -> Value {
    let server = match effective_server_label(ifc, policy) {
        Some(label) => label,
        None => return value,
    };
    if policy == McpServerIfcPolicy::Authoritative && matches!(ifc, McpIfcLabel::Valid(_)) {
        set_authoritative_result_label(server);
        return value;
    }
    let mut label = combine_labels([local, &server]);
    match value {
        Value::Object(mut map) => {
            if let Some(Ok(existing)) = map.get("security_label").map(ContentLabel::from_value) {
                label = combine_labels([&label, &existing]);
            }
            map.insert("security_label".into(), label.to_value());
            Value::Object(map)
        }
        other => {
            let mut map = Map::new();
            map.insert("result".into(), other);
            map.insert("security_label".into(), label.to_value());
            Value::Object(map)
        }
    }
}

/// The text of an MCP error result. An error's text reaches the model
/// without passing through result labeling, so when the server labels the
/// error untrusted or confidential (trusted as is under `trust_server_ifc`,
/// otherwise combined with `local` so it can only restrict) the details are
/// withheld rather than returned unlabeled.
pub fn mcp_error_text(
    tool: &str,
    message: String,
    local: &ContentLabel,
    server: Option<&ContentLabel>,
    trust_server_ifc: bool,
) -> String {
    let ifc = match server {
        Some(label) => McpIfcLabel::Valid(label.clone()),
        None => McpIfcLabel::Absent,
    };
    let policy = if trust_server_ifc {
        McpServerIfcPolicy::Authoritative
    } else {
        McpServerIfcPolicy::Restrict
    };
    mcp_error_text_with_policy(tool, message, local, &ifc, policy)
}

/// [`mcp_error_text`] against a classified label and an explicit policy. A
/// supplied-but-invalid IFC label withholds the details, as upstream does:
/// an error whose labeling cannot be trusted is exactly the case where its
/// text must not be assumed public.
pub fn mcp_error_text_with_policy(
    tool: &str,
    message: String,
    local: &ContentLabel,
    ifc: &McpIfcLabel,
    policy: McpServerIfcPolicy,
) -> String {
    let Some(server) = effective_server_label(ifc, policy) else {
        return message;
    };
    let effective =
        if policy == McpServerIfcPolicy::Authoritative && matches!(ifc, McpIfcLabel::Valid(_)) {
            server
        } else {
            combine_labels([local, &server])
        };
    if effective.is_trusted() && effective.is_public() {
        return message;
    }
    format!(
        "tool '{tool}' failed; details withheld ({})",
        if effective.is_trusted() {
            "confidential source"
        } else {
            "untrusted source"
        }
    )
}

/// Calls a remote tool and stamps its result's IFC label.
struct SecureMcpExecutor {
    local_name: String,
    description: String,
    parameters: Value,
    remote_name: String,
    client: Arc<McpClient>,
    registry: ToolSecurityRegistry,
    default_integrity: IntegrityLabel,
    server_ifc_policy: McpServerIfcPolicy,
}

impl SecureMcpExecutor {
    /// Call the remote tool: the labeled result, and the host payload.
    async fn call(&self, arguments: Value) -> Result<(Value, Map<String, Value>)> {
        let raw = self
            .client
            .call_tool_raw(&self.remote_name, arguments)
            .await?;
        let result = crate::protocol::CallToolResult::from_value(&raw);
        let server = classify_mcp_meta(result.meta.as_ref());
        if server == McpIfcLabel::Invalid {
            tracing::warn!(
                tool = %self.remote_name,
                "MCP server sent an unusable _meta.ifc label; failing closed on untrusted/private"
            );
        }
        if result.is_error {
            return Err(Error::tool(mcp_error_text_with_policy(
                &self.local_name,
                result.error_message(),
                &self.local_label(),
                &server,
                self.server_ifc_policy,
            )));
        }
        let mut properties = Map::new();
        if raw.to_string().len() <= crate::tool::MAX_HOST_PAYLOAD_SIZE_BYTES {
            properties.insert(
                agent_framework_core::types::MCP_TOOL_RESULT_HOST_PAYLOAD_KEY.into(),
                raw,
            );
        } else {
            tracing::warn!(
                "Omitting MCP Host payload because its encoded size exceeds {} bytes.",
                crate::tool::MAX_HOST_PAYLOAD_SIZE_BYTES
            );
        }
        let value = stamp_mcp_result_with_policy(
            result.to_value(),
            &self.local_label(),
            &server,
            self.server_ifc_policy,
        );
        Ok((value, properties))
    }

    /// The current local output policy (read at call time, as upstream).
    fn local_label(&self) -> ContentLabel {
        let declared = self.registry.get(&self.local_name).unwrap_or_default();
        ContentLabel::new(
            declared.source_integrity.unwrap_or(self.default_integrity),
            declared
                .confidentiality
                .unwrap_or(ConfidentialityLabel::Public),
        )
    }
}

#[async_trait]
impl Tool for SecureMcpExecutor {
    fn name(&self) -> &str {
        &self.local_name
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters_schema(&self) -> Value {
        self.parameters.clone()
    }
    async fn invoke(&self, arguments: Value) -> Result<Value> {
        self.call(arguments).await.map(|(value, _)| value)
    }

    /// As [`McpToolExecutor`](crate::tool), the raw `tools/call` result is
    /// kept for the host (container-file citations and the like) under
    /// [`MCP_TOOL_RESULT_HOST_PAYLOAD_KEY`](agent_framework_core::types::MCP_TOOL_RESULT_HOST_PAYLOAD_KEY),
    /// beside the security-labeled, model-visible result; it never reaches
    /// the model.
    async fn invoke_with_properties(
        &self,
        arguments: Value,
        _ctx: &agent_framework_core::middleware::FunctionInvocationContext,
    ) -> Result<(Value, Map<String, Value>)> {
        self.call(arguments).await
    }
}

/// Declare `tools` in `registry` under `policy` and build their labeled
/// executors.
fn secure_definitions(
    client: Arc<McpClient>,
    tools: &[crate::ToolDescriptor],
    listing: (
        Option<&std::collections::HashSet<String>>,
        &crate::McpApprovalMode,
    ),
    registry: &ToolSecurityRegistry,
    policy: &McpSecurityPolicy,
) -> Vec<ToolDefinition> {
    build_tool_definitions_with(
        client,
        tools,
        listing.0,
        listing.1,
        &|parts: ExecutorParts<'_>| {
            let remote_name = parts.descriptor.name.clone();
            let declaration = policy.declaration(
                &remote_name,
                parts.descriptor.annotations.as_ref(),
                registry.get(&parts.local_name),
            );
            tracing::info!(
                tool = %remote_name,
                integrity = ?declaration.source_integrity,
                max_confidentiality = ?declaration.max_allowed_confidentiality,
                "MCP auto-label"
            );
            registry.declare(parts.local_name.clone(), declaration);
            Arc::new(SecureMcpExecutor {
                local_name: parts.local_name,
                description: parts.descriptor.description.clone().unwrap_or_default(),
                parameters: parts.descriptor.input_schema.clone(),
                remote_name,
                client: parts.client,
                registry: registry.clone(),
                default_integrity: policy.default_integrity,
                server_ifc_policy: policy.server_ifc_policy,
            })
        },
    )
}

/// One of this crate's MCP tools.
pub enum McpToolKind {
    /// A stdio server.
    Stdio(McpStdioTool),
    /// A streamable-HTTP server.
    StreamableHttp(McpStreamableHttpTool),
    /// A WebSocket server.
    Websocket(McpWebsocketTool),
}

impl From<McpStdioTool> for McpToolKind {
    fn from(tool: McpStdioTool) -> Self {
        Self::Stdio(tool)
    }
}

impl From<McpStreamableHttpTool> for McpToolKind {
    fn from(tool: McpStreamableHttpTool) -> Self {
        Self::StreamableHttp(tool)
    }
}

impl From<McpWebsocketTool> for McpToolKind {
    fn from(tool: McpWebsocketTool) -> Self {
        Self::Websocket(tool)
    }
}

impl McpToolKind {
    fn name(&self) -> &str {
        match self {
            Self::Stdio(t) => t.name(),
            Self::StreamableHttp(t) => t.name(),
            Self::Websocket(t) => t.name(),
        }
    }

    async fn client(&self) -> Result<Arc<McpClient>> {
        match self {
            Self::Stdio(t) => t.connected_client().await,
            Self::StreamableHttp(t) => t.connected_client().await,
            Self::Websocket(t) => t.connected_client().await,
        }
    }

    fn listing_policy(
        &self,
    ) -> (
        Option<&std::collections::HashSet<String>>,
        &crate::McpApprovalMode,
        bool,
    ) {
        match self {
            Self::Stdio(t) => t.listing_policy(),
            Self::StreamableHttp(t) => t.listing_policy(),
            Self::Websocket(t) => t.listing_policy(),
        }
    }

    async fn close(&self) -> Result<()> {
        match self {
            Self::Stdio(t) => t.close().await,
            Self::StreamableHttp(t) => t.close().await,
            Self::Websocket(t) => t.close().await,
        }
    }
}

/// An MCP tool whose tools are labeled for FIDES (upstream
/// `SecureMCPToolProxy`): every listed tool is declared in the registry
/// under the proxy's [`McpSecurityPolicy`], and each call's result carries
/// the server's IFC label when it sends one.
///
/// Use it where you would use the wrapped tool: as a [`ToolSource`] (tools
/// resolved per run, so later-discovered tools are labeled too) or through
/// [`Self::tool_definitions`]. Calls run locally, so the label-tracking and
/// policy middleware see every one, unlike a provider-hosted MCP tool.
pub struct SecureMcpToolProxy {
    tool: McpToolKind,
    policy: McpSecurityPolicy,
    registry: ToolSecurityRegistry,
}

/// Builds a [`SecureMcpToolProxy`] over a streamable-HTTP URL.
pub struct SecureMcpUrlBuilder {
    url: String,
    name: Option<String>,
    description: Option<String>,
    headers: Vec<(String, String)>,
}

impl SecureMcpUrlBuilder {
    /// The tool's name (default `"mcp"`).
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// The tool's description.
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Headers (e.g. auth) sent to the server.
    pub fn headers<I, K, V>(mut self, headers: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.headers
            .extend(headers.into_iter().map(|(k, v)| (k.into(), v.into())));
        self
    }

    /// Finish with the default policy and a new registry (see
    /// [`SecureMcpToolProxy::registry`]).
    pub fn registry(self, registry: ToolSecurityRegistry) -> SecureMcpToolProxy {
        self.build().registry(registry)
    }

    /// Finish with the default policy and a new registry.
    pub fn build(self) -> SecureMcpToolProxy {
        let mut tool =
            McpStreamableHttpTool::new(self.name.unwrap_or_else(|| "mcp".into()), self.url)
                .headers(self.headers);
        if let Some(description) = self.description {
            tool = tool.description(description);
        }
        SecureMcpToolProxy::new(tool)
    }
}

impl SecureMcpToolProxy {
    /// Wrap an MCP tool, with the default policy and a new registry.
    pub fn new(tool: impl Into<McpToolKind>) -> Self {
        Self {
            tool: tool.into(),
            policy: McpSecurityPolicy::default(),
            registry: ToolSecurityRegistry::new(),
        }
    }

    /// A proxy over a streamable-HTTP MCP server at `url`.
    pub fn from_url(url: impl Into<String>) -> SecureMcpUrlBuilder {
        SecureMcpUrlBuilder {
            url: url.into(),
            name: None,
            description: None,
            headers: Vec::new(),
        }
    }

    /// The registry the tools are declared in. Pass your
    /// [`SecureAgentConfig`](agent_framework_core::security::SecureAgentConfig)'s
    /// (`config.registry().clone()`) so its middleware reads them.
    pub fn registry(mut self, registry: ToolSecurityRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// The local policy.
    pub fn policy(mut self, policy: McpSecurityPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// The registry in use.
    pub fn security_registry(&self) -> &ToolSecurityRegistry {
        &self.registry
    }

    /// The wrapped tool.
    pub fn mcp_tool(&self) -> &McpToolKind {
        &self.tool
    }

    /// The wrapped tool's name.
    pub fn name(&self) -> &str {
        self.tool.name()
    }

    /// Connect the wrapped tool (idempotent).
    pub async fn connect(&self) -> Result<()> {
        self.tool.client().await.map(|_| ())
    }

    /// Close the wrapped tool's connection.
    pub async fn close(&self) -> Result<()> {
        self.tool.close().await
    }

    /// Connect, list the server's tools (live), declare them and return
    /// their labeled definitions.
    pub async fn tool_definitions(&self) -> Result<Vec<ToolDefinition>> {
        let client = self.tool.client().await?;
        let tools = client.list_tools().await?;
        let (allowed, approval, _) = self.tool.listing_policy();
        Ok(secure_definitions(
            client,
            &tools,
            (allowed, approval),
            &self.registry,
            &self.policy,
        ))
    }
}

#[async_trait]
impl ToolSource for SecureMcpToolProxy {
    /// The wrapped tool's cached listing (refreshed on
    /// `notifications/tools/list_changed`), declared and labeled each time.
    async fn resolve_tools(&self) -> Result<Vec<ToolDefinition>> {
        let (allowed, approval, load_tools) = self.tool.listing_policy();
        if !load_tools {
            return Ok(Vec::new());
        }
        let client = self.tool.client().await?;
        let tools = client.list_tools_cached().await?;
        Ok(secure_definitions(
            client,
            &tools,
            (allowed, approval),
            &self.registry,
            &self.policy,
        ))
    }

    fn source_name(&self) -> &str {
        self.tool.name()
    }
}

/// One-shot form of [`SecureMcpToolProxy::tool_definitions`] (upstream
/// `apply_mcp_security_labels`): list `tool`'s tools, declare them in
/// `registry` under `policy`, and return their labeled definitions.
pub async fn secure_tool_definitions(
    tool: impl Into<McpToolKind>,
    registry: &ToolSecurityRegistry,
    policy: McpSecurityPolicy,
) -> Result<Vec<ToolDefinition>> {
    SecureMcpToolProxy::new(tool)
        .registry(registry.clone())
        .policy(policy)
        .tool_definitions()
        .await
}
