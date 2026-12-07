//! Mapping MCP chat-option arguments onto [`ChatOptions`].
//!
//! Upstream copies the selected arguments into its `ChatOptions` mapping
//! verbatim, keyed by name. The Rust [`ChatOptions`] is a typed struct, so
//! well-known keys go to their typed fields and everything else to
//! [`ChatOptions::additional_properties`], which providers forward as
//! request-body extras.

use std::collections::HashMap;

use agent_framework_core::types::ChatOptions;
use serde_json::{Map, Value};

/// Build [`ChatOptions`] from MCP chat-option arguments.
///
/// Typed keys: `model`, `max_tokens` (a non-negative integer, or a float
/// with no fractional part such as `3.0`, which JSON Schema's `integer`
/// accepts), `temperature`, `top_p`, `frequency_penalty`,
/// `presence_penalty`, `seed`, `stop` (a string or an array of strings),
/// `store`, `user` and `metadata` (an object of string values). A typed key
/// whose value does not fit its field, and every other key, goes to
/// [`ChatOptions::additional_properties`] unchanged, so nothing the client
/// sent is silently dropped.
pub fn chat_options_from_arguments(arguments: &Map<String, Value>) -> ChatOptions {
    let mut options = ChatOptions::new();
    for (key, value) in arguments {
        let applied = match key.as_str() {
            "model" => set(&mut options.model, value.as_str().map(str::to_string)),
            "max_tokens" => set(&mut options.max_tokens, as_u32(value)),
            "temperature" => set(&mut options.temperature, as_f32(value)),
            "top_p" => set(&mut options.top_p, as_f32(value)),
            "frequency_penalty" => set(&mut options.frequency_penalty, as_f32(value)),
            "presence_penalty" => set(&mut options.presence_penalty, as_f32(value)),
            "seed" => set(&mut options.seed, as_i64(value)),
            "stop" => set(&mut options.stop, as_stop(value)),
            "store" => set(&mut options.store, value.as_bool()),
            "user" => set(&mut options.user, value.as_str().map(str::to_string)),
            "metadata" => set(&mut options.metadata, as_metadata(value)),
            _ => false,
        };
        if !applied {
            options
                .additional_properties
                .insert(key.clone(), value.clone());
        }
    }
    options
}

fn set<T>(slot: &mut Option<T>, value: Option<T>) -> bool {
    match value {
        Some(v) => {
            *slot = Some(v);
            true
        }
        None => false,
    }
}

fn as_i64(value: &Value) -> Option<i64> {
    value.as_i64().or_else(|| {
        let f = value.as_f64()?;
        (f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64).then_some(f as i64)
    })
}

fn as_u32(value: &Value) -> Option<u32> {
    as_i64(value).and_then(|v| u32::try_from(v).ok())
}

fn as_f32(value: &Value) -> Option<f32> {
    value.as_f64().map(|f| f as f32)
}

fn as_stop(value: &Value) -> Option<Vec<String>> {
    match value {
        Value::String(s) => Some(vec![s.clone()]),
        Value::Array(items) => items
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => None,
    }
}

fn as_metadata(value: &Value) -> Option<HashMap<String, String>> {
    value
        .as_object()?
        .iter()
        .map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn args(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn maps_known_keys_and_keeps_the_rest() {
        let options = chat_options_from_arguments(&args(json!({
            "model": "m",
            "max_tokens": 3.0,
            "temperature": 0.5,
            "top_p": 1,
            "seed": 7,
            "stop": "END",
            "store": false,
            "user": "u",
            "metadata": {"a": "b"},
            "reasoning_effort": "high",
        })));
        assert_eq!(options.model.as_deref(), Some("m"));
        assert_eq!(options.max_tokens, Some(3));
        assert_eq!(options.temperature, Some(0.5));
        assert_eq!(options.top_p, Some(1.0));
        assert_eq!(options.seed, Some(7));
        assert_eq!(options.stop, Some(vec!["END".to_string()]));
        assert_eq!(options.store, Some(false));
        assert_eq!(options.user.as_deref(), Some("u"));
        assert_eq!(options.metadata.unwrap()["a"], "b");
        assert_eq!(
            options.additional_properties["reasoning_effort"],
            json!("high")
        );
    }

    #[test]
    fn ill_typed_known_keys_fall_back_to_additional_properties() {
        let options = chat_options_from_arguments(&args(json!({
            "max_tokens": 3.5,
            "model": 1,
            "metadata": {"a": 1},
        })));
        assert_eq!(options.max_tokens, None);
        assert_eq!(options.model, None);
        assert_eq!(options.additional_properties["max_tokens"], json!(3.5));
        assert_eq!(options.additional_properties["model"], json!(1));
        assert_eq!(options.additional_properties["metadata"], json!({"a": 1}));
    }
}
