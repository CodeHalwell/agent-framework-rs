//! Agent tools over a [`CodeIntelligence`].

use std::sync::Arc;

use agent_framework_core::tools::{FunctionTool, ToolDefinition};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{json, Value};

use crate::intelligence::{
    CodeError, CodeIntelligence, DependencyQuery, DiagnosticQuery, ReferenceQuery, SemanticQuery,
    SymbolQuery,
};
use crate::model::Answer;

/// Tool names, in the order [`code_tools`] returns them.
pub const CODE_SYMBOLS_TOOL: &str = "code_symbols";
/// See [`CODE_SYMBOLS_TOOL`].
pub const CODE_REFERENCES_TOOL: &str = "code_references";
/// See [`CODE_SYMBOLS_TOOL`].
pub const CODE_DEPENDENCIES_TOOL: &str = "code_dependencies";
/// See [`CODE_SYMBOLS_TOOL`].
pub const CODE_DIAGNOSTICS_TOOL: &str = "code_diagnostics";
/// See [`CODE_SYMBOLS_TOOL`].
pub const CODE_SEARCH_TOOL: &str = "code_search";

const AT: &str = "Answer about this revision only; the call fails if the workspace has moved on.";

fn schema(properties: Value, required: &[&str]) -> Value {
    let mut properties = properties;
    properties["at"] = json!({ "type": "string", "description": AT });
    json!({ "type": "object", "properties": properties, "required": required })
}

fn tool<Q, T, F, Fut>(
    intel: &Arc<dyn CodeIntelligence>,
    name: &str,
    description: &str,
    parameters: Value,
    query: F,
) -> ToolDefinition
where
    Q: DeserializeOwned + Send + 'static,
    T: Serialize + Send + 'static,
    F: Fn(Arc<dyn CodeIntelligence>, Q) -> Fut + Send + Sync + Copy + 'static,
    Fut: std::future::Future<Output = Result<Answer<T>, CodeError>> + Send + 'static,
{
    let intel = intel.clone();
    let name_owned = name.to_string();
    FunctionTool::new(name, description, parameters, move |args: Value| {
        let intel = intel.clone();
        let name = name_owned.clone();
        async move {
            let parsed: Q = serde_json::from_value(args).map_err(|e| {
                agent_framework_core::Error::Tool(format!("{name}: bad arguments: {e}"))
            })?;
            let answer = query(intel, parsed)
                .await
                .map_err(|e| agent_framework_core::Error::Tool(format!("{name}: {e}")))?;
            Ok(serde_json::to_value(answer)?)
        }
    })
    .into_definition()
}

/// Read-only tools for each query `intel` supports: `code_symbols`,
/// `code_references`, `code_dependencies`, `code_diagnostics` and
/// `code_search`. Each returns `{revision, items, complete}`, every location
/// carrying the revision, and accepts an optional `at` revision to pin.
pub fn code_tools(intel: Arc<dyn CodeIntelligence>) -> Vec<ToolDefinition> {
    let caps = intel.capabilities();
    let mut tools = Vec::new();
    if caps.symbols {
        tools.push(tool(
            &intel,
            CODE_SYMBOLS_TOOL,
            "Find declared symbols (types, functions, fields, modules) whose name contains the \
             query. Returns each with its qualified name, kind, signature and source location.",
            schema(
                json!({
                    "query": { "type": "string", "description": "Text the name contains." },
                    "kind": { "type": "string", "enum": ["module", "type", "function", "field", "constant", "variable"] },
                    "path_prefix": { "type": "string", "description": "Only under this workspace-relative path." },
                    "limit": { "type": "integer", "minimum": 1 }
                }),
                &["query"],
            ),
            |intel, q: SymbolQuery| async move { intel.symbols(&q).await },
        ));
    }
    if caps.references {
        tools.push(tool(
            &intel,
            CODE_REFERENCES_TOOL,
            "Find every use of a symbol (reads, writes, calls, imports) by its qualified name, \
             as returned by code_symbols.",
            schema(
                json!({
                    "symbol": { "type": "string", "description": "The qualified name." },
                    "limit": { "type": "integer", "minimum": 1 }
                }),
                &["symbol"],
            ),
            |intel, q: ReferenceQuery| async move { intel.references(&q).await },
        ));
    }
    if caps.dependencies {
        tools.push(tool(
            &intel,
            CODE_DEPENDENCIES_TOOL,
            "Walk the dependency graph from a module or package (or return all of it). Set \
             reverse to find what depends on it instead.",
            schema(
                json!({
                    "root": { "type": "string" },
                    "depth": { "type": "integer", "minimum": 1 },
                    "reverse": { "type": "boolean" }
                }),
                &[],
            ),
            |intel, q: DependencyQuery| async move { intel.dependencies(&q).await },
        ));
    }
    if caps.diagnostics {
        tools.push(tool(
            &intel,
            CODE_DIAGNOSTICS_TOOL,
            "List compiler and analyser diagnostics, most serious first.",
            schema(
                json!({
                    "path_prefix": { "type": "string" },
                    "min_severity": { "type": "string", "enum": ["hint", "information", "warning", "error"] },
                    "limit": { "type": "integer", "minimum": 1 }
                }),
                &[],
            ),
            |intel, q: DiagnosticQuery| async move { intel.diagnostics(&q).await },
        ));
    }
    if caps.semantic_search {
        tools.push(tool(
            &intel,
            CODE_SEARCH_TOOL,
            "Search the code by meaning: describe what you are looking for in words.",
            schema(
                json!({
                    "text": { "type": "string" },
                    "limit": { "type": "integer", "minimum": 1 }
                }),
                &["text"],
            ),
            |intel, q: SemanticQuery| async move { intel.semantic_search(&q).await },
        ));
    }
    tools
}
