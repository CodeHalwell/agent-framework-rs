//! A workflow exposed as one MCP tool.
//!
//! Port of upstream's `_workflow_tool.py` (`WorkflowMCPTool`).

use std::fmt;
use std::sync::Arc;

use agent_framework_core::error::{Error, Result};
use agent_framework_core::types::{AgentResponse, Message};
use agent_framework_core::workflow::{Workflow, WorkflowRun};
use agent_framework_mcp::{
    error_codes, CallToolResult, ContentBlock, ListToolsResult, RpcError, ToolDescriptor,
};
use jsonschema::Validator;
use schemars::JsonSchema;
use serde_json::{json, Map, Value};

use crate::conversion::{mcp_from_message, mcp_from_messages, mcp_from_run as agent_from_run};
use crate::errors::{tool_error_result, tool_execution_error, McpToolError};
use crate::schema::{compile, sanitize_name, validate_all};
use crate::target::McpTarget;

const JSON_TYPE_NAMES: &[&str] = &[
    "string", "integer", "number", "boolean", "object", "array", "null",
];

/// A resolved input contract: the tool's (object) input schema, its
/// compiled validator, and whether the workflow input is wrapped under the
/// argument name.
struct InputContract {
    schema: Value,
    validator: Validator,
    wrapped: bool,
}

/// Expose one workflow through an app-owned MCP server.
///
/// The tool's input schema is the workflow's input schema: set it with
/// [`input_schema`](WorkflowMcpToolBuilder::input_schema) or
/// [`input_type`](WorkflowMcpToolBuilder::input_type), or let it be derived
/// from [`Workflow::describe_protocol`] when the start executor accepts
/// exactly one JSON type name (`"string"`, `"object"`, ...). An
/// object-typed schema becomes the tool's top-level arguments; any other is
/// wrapped as the one required property
/// [`argument_name`](WorkflowMcpToolBuilder::argument_name) (default
/// `"input"`).
///
/// Arguments are validated against that schema before
/// [`Workflow::run`]. A run that stops with pending external-input requests
/// is an `is_error` result: the adapter does not own a human-in-the-loop
/// continuation contract, nor checkpoints.
///
/// A [`Workflow`] instance keeps no per-call state between runs here, but
/// one whose executors refuse concurrent shared execution admits only one
/// run at a time; give such a workflow an [`McpTarget::factory`] with
/// caching off so each call builds its own instance.
pub struct WorkflowMcpTool {
    target: McpTarget<Workflow>,
    name: Option<String>,
    description: Option<String>,
    argument_name: String,
    log_error_details: bool,
    explicit: Option<Arc<InputContract>>,
}

impl fmt::Debug for WorkflowMcpTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkflowMcpTool")
            .field("target", &self.target)
            .field("name", &self.name)
            .field("argument_name", &self.argument_name)
            .finish_non_exhaustive()
    }
}

/// Builds a [`WorkflowMcpTool`].
pub struct WorkflowMcpToolBuilder {
    target: McpTarget<Workflow>,
    name: Option<String>,
    description: Option<String>,
    argument_name: String,
    log_error_details: bool,
    input_schema: Option<Value>,
}

impl WorkflowMcpToolBuilder {
    /// The MCP tool name. Defaults to the workflow's name, sanitized as for
    /// agents (`"workflow"` if it has none).
    #[must_use]
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// The MCP tool description. Defaults to the workflow's description (or
    /// `""`).
    #[must_use]
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// The property that holds a non-object workflow input (default
    /// `"input"`).
    #[must_use]
    pub fn argument_name(mut self, name: impl Into<String>) -> Self {
        self.argument_name = name.into();
        self
    }

    /// The workflow's input JSON Schema (trusted application
    /// configuration).
    #[must_use]
    pub fn input_schema(mut self, schema: Value) -> Self {
        self.input_schema = Some(schema);
        self
    }

    /// Derive the workflow's input schema from `T` (the Rust counterpart of
    /// upstream's start-executor input type).
    #[must_use]
    pub fn input_type<T: JsonSchema>(self) -> Self {
        let schema = serde_json::to_value(schemars::schema_for!(T))
            .expect("a schemars schema always serializes");
        self.input_schema(schema)
    }

    /// Whether a failed run's error text is logged; see
    /// [`AgentMcpToolBuilder::log_error_details`](crate::AgentMcpToolBuilder::log_error_details).
    #[must_use]
    pub fn log_error_details(mut self, enabled: bool) -> Self {
        self.log_error_details = enabled;
        self
    }

    /// Validate the configuration.
    ///
    /// # Errors
    ///
    /// [`Error::Configuration`] when the input schema does not compile, or —
    /// for an instance target without an explicit schema — when the
    /// workflow's start executor does not accept exactly one JSON type name.
    /// (A factory target's derived schema is checked per call.)
    pub fn build(self) -> Result<WorkflowMcpTool> {
        let explicit = match &self.input_schema {
            Some(schema) => Some(Arc::new(contract(schema.clone(), &self.argument_name)?)),
            None => None,
        };
        let tool = WorkflowMcpTool {
            target: self.target,
            name: self.name,
            description: self.description,
            argument_name: self.argument_name,
            log_error_details: self.log_error_details,
            explicit,
        };
        if tool.explicit.is_none() && tool.target.is_instance() {
            let workflow = futures::executor::block_on(tool.target.get())?;
            tool.contract_for(&workflow)?;
        }
        Ok(tool)
    }
}

/// The `$id` given to a wrapped workflow input schema that has none, making
/// it an embedded schema resource (see [`contract`]).
const EMBEDDED_INPUT_SCHEMA_ID: &str = "urn:agent-framework:hosting-mcp:workflow-input";

/// Whether `schema` contains a `$ref` anywhere.
fn contains_ref(schema: &Value) -> bool {
    match schema {
        Value::Object(object) => object.contains_key("$ref") || object.values().any(contains_ref),
        Value::Array(items) => items.iter().any(contains_ref),
        _ => false,
    }
}

/// Build the tool's contract from a workflow input schema.
fn contract(input_schema: Value, argument_name: &str) -> Result<InputContract> {
    let wrapped = input_schema.get("type").and_then(Value::as_str) != Some("object");
    let schema = if wrapped {
        let mut inner = input_schema;
        // Nesting the schema under `properties.<argument>` would change what
        // every local reference inside it means: `#`, `#/items` and
        // `#/$defs/...` resolve against the document root, which would now be
        // the wrapper. Giving the input schema its own `$id` makes it an
        // embedded resource, so its references keep resolving against itself
        // (JSON Schema's own mechanism for this, not a rewrite of `$ref`s).
        // A schema that already names itself keeps its identifier, and one
        // with no `$ref` at all is left exactly as upstream advertises it.
        //
        // The validator picks its dialect from the root `$schema`, so the
        // input schema's declaration moves up to the wrapper rather than
        // being dropped: a draft-04 `exclusiveMinimum: true` must not be read
        // under a newer draft. The wrapper itself only uses `type`,
        // `properties`, `required` and `additionalProperties`, which mean the
        // same in every draft from 4 on. Draft 4 (and 3) spell the
        // identifier `id`.
        let has_refs = contains_ref(&inner);
        let mut dialect = None;
        if let Some(object) = inner.as_object_mut() {
            dialect = object.remove("$schema");
            if has_refs {
                let id_key = match dialect.as_ref().and_then(Value::as_str) {
                    Some(uri) if uri.contains("draft-04") || uri.contains("draft-03") => "id",
                    _ => "$id",
                };
                object
                    .entry(id_key)
                    .or_insert_with(|| Value::String(EMBEDDED_INPUT_SCHEMA_ID.to_string()));
            }
        }
        let mut wrapper = json!({
            "type": "object",
            "properties": { argument_name: inner },
            "required": [argument_name],
            "additionalProperties": false,
        });
        if let Some(dialect) = dialect {
            wrapper["$schema"] = dialect;
        }
        wrapper
    } else {
        input_schema
    };
    let validator = compile(&schema)?;
    Ok(InputContract {
        schema,
        validator,
        wrapped,
    })
}

/// The input schema a workflow's protocol declares: exactly one accepted
/// JSON type name.
fn derived_input_schema(workflow: &Workflow) -> Result<Value> {
    let protocol = workflow.describe_protocol();
    match protocol.accepts.as_slice() {
        [only] if !protocol.accepts_all && JSON_TYPE_NAMES.contains(&only.as_str()) => {
            Ok(json!({ "type": only }))
        }
        _ => Err(Error::Configuration(format!(
            "MCP workflow tools require exactly one start-executor input type that is a JSON \
             type name; found {}. Set input_schema or input_type.",
            if protocol.accepts_all {
                "an executor accepting any input".to_string()
            } else {
                format!("{:?}", protocol.accepts)
            }
        ))),
    }
}

impl WorkflowMcpTool {
    /// Start building a tool for `target` (a [`Workflow`], an
    /// `Arc<Workflow>`, or an [`McpTarget`] with a factory).
    pub fn builder(target: impl Into<McpTarget<Workflow>>) -> WorkflowMcpToolBuilder {
        WorkflowMcpToolBuilder {
            target: target.into(),
            name: None,
            description: None,
            argument_name: "input".to_string(),
            log_error_details: false,
            input_schema: None,
        }
    }

    /// A tool for `target` with every default.
    pub fn new(target: impl Into<McpTarget<Workflow>>) -> Result<Self> {
        Self::builder(target).build()
    }

    fn contract_for(&self, workflow: &Workflow) -> Result<Arc<InputContract>> {
        match &self.explicit {
            Some(contract) => Ok(contract.clone()),
            None => Ok(Arc::new(contract(
                derived_input_schema(workflow)?,
                &self.argument_name,
            )?)),
        }
    }

    fn tool_for(&self, workflow: &Workflow) -> Result<(ToolDescriptor, Arc<InputContract>)> {
        let contract = self.contract_for(workflow)?;
        let name = self
            .name
            .clone()
            .unwrap_or_else(|| sanitize_name(workflow.name().unwrap_or_default(), "workflow"));
        let description = self
            .description
            .clone()
            .unwrap_or_else(|| workflow.description().unwrap_or_default().to_string());
        Ok((
            ToolDescriptor {
                name,
                description: Some(description),
                input_schema: contract.schema.clone(),
                output_schema: None,
                execution: None,
                annotations: None,
            },
            contract,
        ))
    }

    /// The native MCP `tools/list` result: this one tool.
    pub async fn list_tools(&self) -> Result<ListToolsResult> {
        Ok(ListToolsResult {
            tools: vec![self.tool().await?],
            next_cursor: None,
        })
    }

    /// The native MCP tool definition for the (resolved) workflow.
    pub async fn tool(&self) -> Result<ToolDescriptor> {
        let workflow = self.target.get().await?;
        Ok(self.tool_for(&workflow)?.0)
    }

    /// Convert a completed workflow run's outputs into MCP content blocks.
    ///
    /// An [`AgentResponse`], a list of [`Message`]s or a [`Message`] output
    /// is converted as by [`mcp_from_run`](crate::mcp_from_run); a string
    /// becomes a text block; anything else, its compact JSON text.
    ///
    /// # Errors
    ///
    /// [`Error::Workflow`] when the run has pending external-input requests;
    /// conversion errors as [`mcp_from_run`](crate::mcp_from_run).
    pub fn mcp_from_run(&self, run: &WorkflowRun) -> Result<Vec<ContentBlock>> {
        if !run.pending_requests().is_empty() {
            return Err(Error::Workflow(
                "The workflow requires external input. WorkflowMcpTool does not manage \
                 human-in-the-loop continuation; handle it in the application contract."
                    .into(),
            ));
        }
        outputs_to_blocks(run.outputs())
    }

    /// Run the workflow for a native MCP `tools/call`.
    ///
    /// # Errors
    ///
    /// [`McpToolError::Protocol`] (`INVALID_PARAMS`) for an unknown tool name
    /// or arguments that do not satisfy the input schema (every failing JSON
    /// path and keyword is listed; values never are). Target resolution,
    /// schema derivation, run and conversion failures are an `is_error`
    /// result with the text `Error executing tool <name>`; a run waiting for
    /// external input is an `is_error` result saying so.
    pub async fn call_tool(
        &self,
        name: &str,
        arguments: Option<&Map<String, Value>>,
    ) -> std::result::Result<CallToolResult, McpToolError> {
        let fallback_name = self.name.as_deref().unwrap_or(name);
        let workflow = match self.target.get().await {
            Ok(workflow) => workflow,
            Err(e) => return Ok(self.execution_error(fallback_name, &e)),
        };
        let (tool, contract) = match self.tool_for(&workflow) {
            Ok(resolved) => resolved,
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
        let arguments = Value::Object(arguments.unwrap_or(&empty).clone());
        validate_all(&contract.validator, &arguments)?;
        let input = if contract.wrapped {
            match arguments.get(&self.argument_name) {
                Some(value) => value.clone(),
                None => {
                    return Err(RpcError::new(
                        error_codes::INVALID_PARAMS,
                        format!("MCP tool arguments must include '{}'.", self.argument_name),
                    )
                    .into())
                }
            }
        } else {
            arguments
        };

        let run = match workflow.run(input).await {
            Ok(run) => run,
            Err(e) => return Ok(self.execution_error(&tool.name, &e)),
        };
        if !run.pending_requests().is_empty() {
            tracing::warn!(
                tool = %tool.name,
                "MCP tool stopped: the workflow requested external input, which WorkflowMcpTool does not manage."
            );
            return Ok(tool_error_result(format!(
                "Error executing tool {}: the workflow requires external input, which this tool \
                 does not support.",
                tool.name
            )));
        }
        Ok(match outputs_to_blocks(run.outputs()) {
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

impl From<Workflow> for McpTarget<Workflow> {
    fn from(workflow: Workflow) -> Self {
        McpTarget::instance(Arc::new(workflow))
    }
}

/// Workflow outputs are JSON values; recover the agent-shaped ones (the
/// same shapes `WorkflowAgent` recognizes) and convert the rest as text.
fn outputs_to_blocks(outputs: Vec<Value>) -> Result<Vec<ContentBlock>> {
    let mut blocks = Vec::new();
    for output in outputs {
        if let Ok(response) = serde_json::from_value::<AgentResponse>(output.clone()) {
            blocks.extend(agent_from_run(&response)?);
        } else if let Some(messages) = serde_json::from_value::<Vec<Message>>(output.clone())
            .ok()
            .filter(|m| !m.is_empty())
        {
            blocks.extend(mcp_from_messages(&messages)?);
        } else if let Ok(message) = serde_json::from_value::<Message>(output.clone()) {
            blocks.extend(mcp_from_message(&message)?);
        } else if let Value::String(text) = output {
            blocks.push(ContentBlock::Text(text));
        } else {
            blocks.push(ContentBlock::Text(output.to_string()));
        }
    }
    Ok(blocks)
}
