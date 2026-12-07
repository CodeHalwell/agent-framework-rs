//! An agent exposed as one MCP tool.
//!
//! Port of upstream's `_agent_tool.py` (`AgentMCPTool`).

use std::any::TypeId;
use std::collections::HashSet;
use std::fmt;
#[cfg(feature = "session-store")]
use std::sync::Arc;

use agent_framework_core::agent::{AgentRunOptions, AgentRunStream, SupportsAgentRun};
use agent_framework_core::error::{Error, Result};
use agent_framework_core::session::AgentSession;
#[cfg(feature = "session-store")]
use agent_framework_core::session_store::{AgentSessionStore, AgentSessionStoreKey};
use agent_framework_core::types::{AgentResponse, Message};
use agent_framework_core::workflow::WorkflowAgent;
use agent_framework_mcp::{
    error_codes, CallToolResult, ContentBlock, ListToolsResult, RpcError, ToolDescriptor,
};
use async_trait::async_trait;
use jsonschema::Validator;
use serde_json::{json, Map, Value};

use crate::conversion::{mcp_from_run, mcp_to_run, McpRunArgs};
use crate::errors::{tool_execution_error, McpToolError};
use crate::schema::{compile, sanitize_name, validate_first};
use crate::target::McpTarget;

/// The partition under which [`AgentMcpTool::call_tool`] scopes a session
/// id to its `session_owner`.
#[cfg(feature = "session-store")]
pub const SESSION_OWNER_PARTITION: &str = "owner";

#[cfg(feature = "session-store")]
#[derive(Clone)]
struct SessionBinding {
    store: Arc<dyn AgentSessionStore>,
    parameter: String,
}

/// Expose one agent through an app-owned MCP server.
///
/// The adapter generates the native MCP tool definition
/// ([`list_tools`](Self::list_tools)) and runs the agent for a `tools/call`
/// ([`call_tool`](Self::call_tool)), validating the arguments against that
/// same definition first, so listing, parsing, execution, result conversion
/// and optional session persistence cannot drift apart. It does not create
/// an MCP server, register handlers, choose a transport, or derive trusted
/// session identifiers: the application does, and calls these two methods
/// from its own `tools/list` and `tools/call` handlers.
///
/// # Input schema
///
/// ```json
/// {
///   "type": "object",
///   "properties": {
///     "<argument_name>": {"type": "string", "description": "<argument_description or 'Task for <tool name>'>"},
///     "...parameters": {},
///     "...chat_option_parameters": {}
///   },
///   "required": ["<argument_name>", "...required parameters, in declaration order"],
///   "additionalProperties": false
/// }
/// ```
///
/// Parameter schemas are trusted application configuration, not client
/// input. Validation is synchronous; JSON Schema `pattern`s use a
/// backtracking engine (`fancy-regex`, with its default backtracking limit),
/// so choose patterns with predictable matching time.
///
/// # Not supported
///
/// A [`WorkflowAgent`] target is refused by [`build`](AgentMcpToolBuilder::build);
/// use [`WorkflowMcpTool`](crate::WorkflowMcpTool) for workflows. The check
/// is by type, so it only sees a `WorkflowAgent` when `A` *is*
/// `WorkflowAgent`; one hidden behind `dyn SupportsAgentRun` is not caught.
pub struct AgentMcpTool<A: SupportsAgentRun + ?Sized + 'static = dyn SupportsAgentRun> {
    target: McpTarget<A>,
    name: Option<String>,
    description: Option<String>,
    argument_name: String,
    argument_description: Option<String>,
    parameters: Vec<(String, Value)>,
    chat_option_parameters: Vec<(String, Value)>,
    required_parameters: Vec<String>,
    #[cfg(feature = "session-store")]
    session: Option<SessionBinding>,
    log_error_details: bool,
    validator: Validator,
}

impl<A: SupportsAgentRun + ?Sized + 'static> fmt::Debug for AgentMcpTool<A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentMcpTool")
            .field("target", &self.target)
            .field("name", &self.name)
            .field("argument_name", &self.argument_name)
            .field("parameters", &self.parameters)
            .field("chat_option_parameters", &self.chat_option_parameters)
            .field("required_parameters", &self.required_parameters)
            .finish_non_exhaustive()
    }
}

/// Builds an [`AgentMcpTool`].
pub struct AgentMcpToolBuilder<A: SupportsAgentRun + ?Sized + 'static> {
    target: McpTarget<A>,
    name: Option<String>,
    description: Option<String>,
    argument_name: String,
    argument_description: Option<String>,
    parameters: Vec<(String, Value)>,
    required_parameters: Vec<String>,
    chat_option_parameters: Vec<(String, Value)>,
    #[cfg(feature = "session-store")]
    session: Option<SessionBinding>,
    log_error_details: bool,
}

impl<A: SupportsAgentRun + ?Sized + 'static> AgentMcpToolBuilder<A> {
    /// The MCP tool name. Defaults to the agent's name, with each run of
    /// characters outside `[A-Za-z0-9_.-]` replaced by `_` and leading and
    /// trailing `_` trimmed (`"agent"` if nothing is left).
    #[must_use]
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// The MCP tool description. Defaults to the agent's description (or
    /// `""`).
    #[must_use]
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// The name of the main string argument (default `"task"`).
    #[must_use]
    pub fn argument_name(mut self, name: impl Into<String>) -> Self {
        self.argument_name = name.into();
        self
    }

    /// The description of the main argument (default
    /// `"Task for <tool name>"`).
    #[must_use]
    pub fn argument_description(mut self, description: impl Into<String>) -> Self {
        self.argument_description = Some(description.into());
        self
    }

    /// Add an app-owned parameter with its JSON Schema. Its value stays in
    /// the MCP arguments ([`McpRunArgs::arguments`]) and is not sent to the
    /// model client. Parameters keep their declaration order.
    #[must_use]
    pub fn parameter(mut self, name: impl Into<String>, schema: Value) -> Self {
        self.parameters.push((name.into(), schema));
        self
    }

    /// Add several app-owned parameters; see [`parameter`](Self::parameter).
    #[must_use]
    pub fn parameters<N: Into<String>>(
        mut self,
        parameters: impl IntoIterator<Item = (N, Value)>,
    ) -> Self {
        self.parameters
            .extend(parameters.into_iter().map(|(n, s)| (n.into(), s)));
        self
    }

    /// Mark a parameter or chat-option parameter as required.
    #[must_use]
    pub fn required_parameter(mut self, name: impl Into<String>) -> Self {
        self.required_parameters.push(name.into());
        self
    }

    /// Mark several parameters as required.
    #[must_use]
    pub fn required_parameters<N: Into<String>>(
        mut self,
        names: impl IntoIterator<Item = N>,
    ) -> Self {
        self.required_parameters
            .extend(names.into_iter().map(Into::into));
        self
    }

    /// Add a parameter whose value is copied into the run's chat options
    /// (see [`chat_options_from_arguments`](crate::chat_options_from_arguments)).
    /// A valid value overrides the agent's default for that option.
    #[must_use]
    pub fn chat_option_parameter(mut self, name: impl Into<String>, schema: Value) -> Self {
        self.chat_option_parameters.push((name.into(), schema));
        self
    }

    /// Add several chat-option parameters.
    #[must_use]
    pub fn chat_option_parameters<N: Into<String>>(
        mut self,
        parameters: impl IntoIterator<Item = (N, Value)>,
    ) -> Self {
        self.chat_option_parameters
            .extend(parameters.into_iter().map(|(n, s)| (n.into(), s)));
        self
    }

    /// Persist an [`AgentSession`] per session id: each call loads the
    /// session stored under the string argument `session_id_parameter`
    /// (which must be declared with [`parameter`](Self::parameter), and is
    /// always marked required), runs the agent with it, and saves it back.
    ///
    /// The session id is a tool argument, so the client chooses it. The
    /// application must authorize it, serialize concurrent calls for one
    /// session, and pass `session_owner` to
    /// [`call_tool`](AgentMcpTool::call_tool) when more than one principal
    /// reaches the server. Stores scope sessions by
    /// [`SupportsAgentRun::id`], so give a factory-built agent a stable id.
    #[cfg(feature = "session-store")]
    #[cfg_attr(docsrs, doc(cfg(feature = "session-store")))]
    #[must_use]
    pub fn session_store(
        mut self,
        store: Arc<dyn AgentSessionStore>,
        session_id_parameter: impl Into<String>,
    ) -> Self {
        self.session = Some(SessionBinding {
            store,
            parameter: session_id_parameter.into(),
        });
        self
    }

    /// Whether a failed run's error text is written to the `tracing` log
    /// (default `false`; the error's kind is always logged). Error text can
    /// hold provider error bodies, endpoints or file paths. It never reaches
    /// the client either way.
    #[must_use]
    pub fn log_error_details(mut self, enabled: bool) -> Self {
        self.log_error_details = enabled;
        self
    }

    /// Validate the configuration and compile the input schema.
    ///
    /// # Errors
    ///
    /// [`Error::Configuration`] when a parameter name repeats the main
    /// argument or another parameter, a required parameter (or the session
    /// parameter) is not declared, a parameter schema does not compile, or
    /// the target is a [`WorkflowAgent`].
    pub fn build(self) -> Result<AgentMcpTool<A>> {
        if TypeId::of::<A>() == TypeId::of::<WorkflowAgent>() {
            return Err(Error::Configuration(
                "AgentMcpTool does not accept WorkflowAgent targets; use WorkflowMcpTool for workflows."
                    .into(),
            ));
        }
        let mut seen = HashSet::new();
        for (name, _) in &self.parameters {
            if !seen.insert(name.as_str()) {
                return Err(Error::Configuration(format!(
                    "Additional parameter '{name}' is declared more than once."
                )));
            }
        }
        let parameter_names = seen;
        let mut chat_option_names = HashSet::new();
        for (name, _) in &self.chat_option_parameters {
            if !chat_option_names.insert(name.as_str()) {
                return Err(Error::Configuration(format!(
                    "Chat option parameter '{name}' is declared more than once."
                )));
            }
        }
        if parameter_names.contains(self.argument_name.as_str())
            || chat_option_names.contains(self.argument_name.as_str())
        {
            return Err(Error::Configuration(format!(
                "Main argument '{}' must not be repeated in additional parameters.",
                self.argument_name
            )));
        }
        if !parameter_names.is_disjoint(&chat_option_names) {
            return Err(Error::Configuration(
                "Additional parameters and chat option parameters must have distinct names.".into(),
            ));
        }
        #[cfg_attr(not(feature = "session-store"), allow(unused_mut))]
        let mut required: HashSet<&str> = self
            .required_parameters
            .iter()
            .map(String::as_str)
            .collect();
        #[cfg(feature = "session-store")]
        if let Some(session) = &self.session {
            if !parameter_names.contains(session.parameter.as_str()) {
                return Err(Error::Configuration(
                    "session_id_parameter must name an additional parameter.".into(),
                ));
            }
            required.insert(session.parameter.as_str());
        }
        let mut undefined: Vec<&str> = required
            .iter()
            .copied()
            .filter(|n| !parameter_names.contains(n) && !chat_option_names.contains(n))
            .collect();
        if !undefined.is_empty() {
            undefined.sort_unstable();
            return Err(Error::Configuration(format!(
                "Required parameters are not defined: {undefined:?}"
            )));
        }
        let required_parameters: Vec<String> = self
            .parameters
            .iter()
            .chain(&self.chat_option_parameters)
            .map(|(n, _)| n.clone())
            .filter(|n| required.contains(n.as_str()))
            .collect();

        let mut tool = AgentMcpTool {
            target: self.target,
            name: self.name,
            description: self.description,
            argument_name: self.argument_name,
            argument_description: self.argument_description,
            parameters: self.parameters,
            chat_option_parameters: self.chat_option_parameters,
            required_parameters,
            #[cfg(feature = "session-store")]
            session: self.session,
            log_error_details: self.log_error_details,
            // Placeholder, replaced just below.
            validator: compile(&json!({}))?,
        };
        // The schema's only target-dependent part is the main argument's
        // default description, which does not affect validation.
        tool.validator = compile(&tool.input_schema("agent"))?;
        Ok(tool)
    }
}

impl<A: SupportsAgentRun + ?Sized + 'static> AgentMcpTool<A> {
    /// Start building a tool for `target` (an `Arc<A>`, or an
    /// [`McpTarget`] with a factory).
    pub fn builder(target: impl Into<McpTarget<A>>) -> AgentMcpToolBuilder<A> {
        AgentMcpToolBuilder {
            target: target.into(),
            name: None,
            description: None,
            argument_name: "task".to_string(),
            argument_description: None,
            parameters: Vec::new(),
            required_parameters: Vec::new(),
            chat_option_parameters: Vec::new(),
            #[cfg(feature = "session-store")]
            session: None,
            log_error_details: false,
        }
    }

    /// A tool for `target` with every default.
    pub fn new(target: impl Into<McpTarget<A>>) -> Result<Self> {
        Self::builder(target).build()
    }

    /// The main argument's name.
    pub fn argument_name(&self) -> &str {
        &self.argument_name
    }

    /// The required parameters (excluding the main argument), in
    /// declaration order.
    pub fn required_parameters(&self) -> &[String] {
        &self.required_parameters
    }

    /// The native MCP `tools/list` result: this one tool.
    ///
    /// # Errors
    ///
    /// When target resolution fails, or the tool has no name override and
    /// the agent no name.
    pub async fn list_tools(&self) -> Result<ListToolsResult> {
        Ok(ListToolsResult {
            tools: vec![self.tool().await?],
            next_cursor: None,
        })
    }

    /// The native MCP tool definition for the (resolved) target agent.
    pub async fn tool(&self) -> Result<ToolDescriptor> {
        let target = self.target.get().await?;
        self.tool_for_target(&*target)
    }

    fn tool_for_target(&self, target: &A) -> Result<ToolDescriptor> {
        let name = match &self.name {
            Some(name) => name.clone(),
            None => match target.name() {
                Some(agent_name) => sanitize_name(agent_name, "agent"),
                None => {
                    return Err(Error::Configuration(
                        "MCP tool name requires either an override or an agent name.".into(),
                    ))
                }
            },
        };
        let description = self
            .description
            .clone()
            .unwrap_or_else(|| target.description().unwrap_or_default().to_string());
        Ok(ToolDescriptor {
            input_schema: self.input_schema(&name),
            name,
            description: Some(description),
            output_schema: None,
            execution: None,
            annotations: None,
        })
    }

    fn input_schema(&self, tool_name: &str) -> Value {
        let mut properties = Map::new();
        properties.insert(
            self.argument_name.clone(),
            json!({
                "type": "string",
                "description": self
                    .argument_description
                    .clone()
                    .unwrap_or_else(|| format!("Task for {tool_name}")),
            }),
        );
        for (name, schema) in self.parameters.iter().chain(&self.chat_option_parameters) {
            properties.insert(name.clone(), schema.clone());
        }
        let mut required = vec![Value::String(self.argument_name.clone())];
        required.extend(self.required_parameters.iter().cloned().map(Value::String));
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        })
    }

    /// Convert this tool's MCP arguments into run arguments (no schema
    /// validation; see [`mcp_to_run`]).
    pub fn mcp_to_run(
        &self,
        arguments: Option<&Map<String, Value>>,
    ) -> std::result::Result<McpRunArgs, RpcError> {
        mcp_to_run(
            arguments,
            &self.argument_name,
            self.chat_option_parameters.iter().map(|(n, _)| n.as_str()),
        )
    }

    /// Convert agent output into this tool's MCP result content; see
    /// [`mcp_from_run`].
    pub fn mcp_from_run(&self, response: &AgentResponse) -> Result<Vec<ContentBlock>> {
        mcp_from_run(response)
    }

    /// Run the agent for a native MCP `tools/call`.
    ///
    /// In order: an empty `session_owner` is refused; the target is
    /// resolved; `name` must be this tool's name; `arguments` (`None` as
    /// `{}`) must satisfy the complete input schema, nested constraints
    /// included; then the agent runs — with the stored session when a
    /// session store is configured — and its output is converted. Nothing
    /// runs and no session is read or written until validation has passed.
    ///
    /// `session_owner` is the authenticated principal that owns the session,
    /// derived by the application from its own authentication, never from
    /// tool arguments. When set, the session is stored under the session id
    /// plus an `owner` partition ([`SESSION_OWNER_PARTITION`]), so the same
    /// id under another owner is a different conversation. Pass it on every
    /// call that uses the store. Ignored without a session store.
    ///
    /// # Errors
    ///
    /// [`McpToolError::Protocol`] (`INVALID_PARAMS`) for an unknown tool
    /// name or invalid arguments; the message names the failing JSON path and
    /// schema keyword, never the value. [`McpToolError::InvalidOwner`] for an
    /// empty owner.
    ///
    /// Any failure after that — target resolution, the run, the session
    /// store, or result conversion (including output that requires user
    /// input) — is an `Ok` result with `is_error: true` and the text
    /// `Error executing tool <name>`; the error is logged, not sent. With a
    /// session store, the session is saved before conversion, so a run that
    /// paused for input keeps its pending request in the stored session.
    pub async fn call_tool(
        &self,
        name: &str,
        arguments: Option<&Map<String, Value>>,
        session_owner: Option<&str>,
    ) -> std::result::Result<CallToolResult, McpToolError> {
        if session_owner.is_some_and(|o| o.trim().is_empty()) {
            return Err(McpToolError::InvalidOwner);
        }
        let fallback_name = self.name.as_deref().unwrap_or(name);
        let target = match self.target.get().await {
            Ok(target) => target,
            Err(e) => return Ok(self.execution_error(fallback_name, &e)),
        };
        let tool = match self.tool_for_target(&target) {
            Ok(tool) => tool,
            Err(e) => return Ok(self.execution_error(fallback_name, &e)),
        };
        if name != tool.name {
            return Err(RpcError::new(
                error_codes::INVALID_PARAMS,
                format!("Unknown MCP tool: {name}"),
            )
            .into());
        }
        let empty = Map::new();
        let arguments = arguments.unwrap_or(&empty);
        validate_first(&self.validator, &Value::Object(arguments.clone()))?;
        let run = self.mcp_to_run(Some(arguments))?;

        #[cfg(feature = "session-store")]
        let session_key = match &self.session {
            None => None,
            Some(binding) => {
                let session_id = arguments
                    .get(&binding.parameter)
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        RpcError::new(
                            error_codes::INVALID_PARAMS,
                            format!(
                                "MCP tool argument '{}' must be a non-empty string.",
                                binding.parameter
                            ),
                        )
                    })?;
                let key =
                    AgentSessionStoreKey::new(session_id).and_then(|key| match session_owner {
                        Some(owner) => key.with_partition(SESSION_OWNER_PARTITION, owner),
                        None => Ok(key),
                    });
                match key {
                    Ok(key) => Some((binding.store.clone(), key)),
                    Err(e) => return Ok(self.execution_error(&tool.name, &e)),
                }
            }
        };
        #[cfg(not(feature = "session-store"))]
        let _ = session_owner;

        let agent = AsDyn(&*target);
        #[cfg(feature = "session-store")]
        let result = match session_key {
            None => run_and_convert(&agent, run, None).await,
            Some((store, key)) => run_with_session(&agent, run, store.as_ref(), &key).await,
        };
        #[cfg(not(feature = "session-store"))]
        let result = run_and_convert(&agent, run, None).await;

        Ok(match result {
            Ok(content) => CallToolResult {
                content,
                ..Default::default()
            },
            Err(e) => self.execution_error(&tool.name, &e),
        })
    }

    fn execution_error(&self, tool_name: &str, error: &Error) -> CallToolResult {
        tool_execution_error(tool_name, error, self.log_error_details)
    }
}

async fn run_and_convert(
    agent: &dyn SupportsAgentRun,
    run: McpRunArgs,
    session: Option<&mut AgentSession>,
) -> Result<Vec<ContentBlock>> {
    let response = agent
        .run_with_options(run.messages, session, run.options)
        .await?;
    mcp_from_run(&response)
}

#[cfg(feature = "session-store")]
async fn run_with_session(
    agent: &dyn SupportsAgentRun,
    run: McpRunArgs,
    store: &dyn AgentSessionStore,
    key: &AgentSessionStoreKey,
) -> Result<Vec<ContentBlock>> {
    let mut session = store.get_or_create_session(agent, key).await?;
    let response = agent
        .run_with_options(run.messages, Some(&mut session), run.options)
        .await?;
    // Saved before conversion, as upstream: an input pause keeps its
    // pending request in the stored session even though the call fails.
    store.save_session(agent, key, &session).await?;
    mcp_from_run(&response)
}

/// Views a possibly unsized `A` as `dyn SupportsAgentRun`, which the session
/// store needs and an unsized generic cannot coerce to.
struct AsDyn<'a, A: SupportsAgentRun + ?Sized>(&'a A);

#[async_trait]
impl<A: SupportsAgentRun + ?Sized> SupportsAgentRun for AsDyn<'_, A> {
    async fn run(
        &self,
        messages: Vec<Message>,
        session: Option<&mut AgentSession>,
    ) -> Result<AgentResponse> {
        self.0.run(messages, session).await
    }

    async fn run_with_options(
        &self,
        messages: Vec<Message>,
        session: Option<&mut AgentSession>,
        options: AgentRunOptions,
    ) -> Result<AgentResponse> {
        self.0.run_with_options(messages, session, options).await
    }

    async fn run_stream(
        &self,
        messages: Vec<Message>,
        session: Option<AgentSession>,
        options: Option<AgentRunOptions>,
    ) -> Result<AgentRunStream> {
        self.0.run_stream(messages, session, options).await
    }

    fn id(&self) -> &str {
        self.0.id()
    }

    fn name(&self) -> Option<&str> {
        self.0.name()
    }

    fn description(&self) -> Option<&str> {
        self.0.description()
    }

    fn display_name(&self) -> String {
        self.0.display_name()
    }

    fn create_session(&self) -> AgentSession {
        self.0.create_session()
    }
}
