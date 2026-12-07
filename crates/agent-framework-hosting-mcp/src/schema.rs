//! Tool names and JSON Schema validation shared by both adapters.

use agent_framework_core::error::{Error, Result};
use agent_framework_mcp::{error_codes, RpcError};
use jsonschema::paths::{Location, LocationSegment};
use jsonschema::Validator;
use serde_json::Value;

use crate::errors::{json_path, PathSegment};

/// Upstream's `re.sub(r"[^a-zA-Z0-9_.-]+", "_", name).strip("_") or fallback`.
pub(crate) fn sanitize_name(name: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut in_run = false;
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
            out.push(c);
            in_run = false;
        } else if !in_run {
            out.push('_');
            in_run = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Compile `schema`. Remote `$ref`s are never fetched: the crate is built
/// without `jsonschema`'s HTTP and file resolvers, so one fails to compile.
pub(crate) fn compile(schema: &Value) -> Result<Validator> {
    jsonschema::validator_for(schema)
        .map_err(|e| Error::Configuration(format!("invalid MCP tool input schema: {e}")))
}

fn path(location: &Location) -> String {
    let segments: Vec<LocationSegment<'_>> = location.iter().collect();
    json_path(segments.iter().map(|s| match s {
        LocationSegment::Property(p) => PathSegment::Key(p.as_ref()),
        LocationSegment::Index(i) => PathSegment::Index(*i),
    }))
}

/// Validate `instance`, reporting the first failure's JSON path and keyword
/// only — never the value (upstream's agent-tool message).
pub(crate) fn validate_first(
    validator: &Validator,
    instance: &Value,
) -> std::result::Result<(), RpcError> {
    match validator.iter_errors(instance).next() {
        None => Ok(()),
        Some(e) => Err(RpcError::new(
            error_codes::INVALID_PARAMS,
            format!(
                "Invalid MCP tool arguments at {} (failed '{}').",
                path(e.instance_path()),
                e.kind().keyword()
            ),
        )),
    }
}

/// Validate `instance`, reporting every failure's JSON path and keyword
/// (upstream's workflow-tool message shape).
pub(crate) fn validate_all(
    validator: &Validator,
    instance: &Value,
) -> std::result::Result<(), RpcError> {
    let details: Vec<String> = validator
        .iter_errors(instance)
        .map(|e| {
            format!(
                "{} (failed '{}')",
                path(e.instance_path()),
                e.kind().keyword()
            )
        })
        .collect();
    if details.is_empty() {
        Ok(())
    } else {
        Err(RpcError::new(
            error_codes::INVALID_PARAMS,
            format!("Invalid MCP tool arguments: {}.", details.join("; ")),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_like_upstream() {
        assert_eq!(sanitize_name("Research Agent", "agent"), "Research_Agent");
        assert_eq!(sanitize_name("  a//b  ", "agent"), "a_b");
        assert_eq!(sanitize_name("ok.name-1_x", "agent"), "ok.name-1_x");
        assert_eq!(sanitize_name("!!!", "agent"), "agent");
        assert_eq!(sanitize_name("", "workflow"), "workflow");
        assert_eq!(sanitize_name("é", "agent"), "agent");
    }
}
