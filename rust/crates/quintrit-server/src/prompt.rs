//! The one place that decides how a chat becomes a prompt: which roles and contents of a request are accepted, which
//! format the prompt has and which sequences end an answer.

use crate::error::ApiError;
use quintrit_runtime::{default_chat_stop_sequences, format_chat_prompt, ChatMessage, ModelArchitecture};
use serde_json::{Map, Value};

/// A chat turned into the input of a generation.
#[derive(Debug)]
pub(crate) struct ChatPrompt {
    /// The text to continue.
    pub(crate) prompt: String,
    /// The stop sequences of the chat format; those of the request come on top.
    pub(crate) stops: Vec<String>,
}

/// Checks the `messages` of a request and formats them for a model of architecture `arch`.
pub(crate) fn chat_prompt(messages: Option<&Value>, arch: ModelArchitecture) -> Result<ChatPrompt, ApiError> {
    let items = match messages {
        Some(Value::Array(items)) if !items.is_empty() => items,
        _ => return Err(ApiError::invalid("'messages' must be a non-empty array")),
    };
    let messages = items.iter().enumerate().map(|(i, item)| message(i, item)).collect::<Result<Vec<_>, _>>()?;
    Ok(ChatPrompt {
        prompt: format_chat_prompt(&messages, arch),
        stops: default_chat_stop_sequences(arch).iter().map(|s| s.to_string()).collect(),
    })
}

fn message(index: usize, value: &Value) -> Result<ChatMessage, ApiError> {
    let Value::Object(fields) = value else {
        return Err(ApiError::invalid(format!("'messages[{index}]' must be an object")));
    };
    if requests_tools(fields) {
        return Err(ApiError::unsupported(format!(
            "'messages[{index}]' contains a tool call: tool calling is not supported yet"
        )));
    }
    let role = match fields.get("role").and_then(Value::as_str) {
        Some("system" | "developer") => "system",
        Some("user") => "user",
        Some("assistant") => "assistant",
        Some("tool" | "function") => {
            return Err(ApiError::unsupported(format!(
                "'messages[{index}]' has a tool role: tool calling is not supported yet"
            )));
        }
        Some(other) => {
            return Err(ApiError::invalid(format!(
                "'messages[{index}].role' must be system, developer, user or assistant, not '{other}'"
            )));
        }
        None => return Err(ApiError::invalid(format!("'messages[{index}].role' must be a string"))),
    };
    Ok(ChatMessage { role: role.to_string(), content: content(index, fields.get("content"))?, name: None })
}

/// Whether a message carries the calls of an assistant that uses tools.
fn requests_tools(fields: &Map<String, Value>) -> bool {
    let calls = match fields.get("tool_calls") {
        None | Some(Value::Null) => false,
        Some(Value::Array(calls)) => !calls.is_empty(),
        Some(_) => true,
    };
    calls || fields.get("function_call").is_some_and(|v| !v.is_null())
}

/// The text of a content: a string, or an array of text parts, which are joined as they are.
fn content(index: usize, value: Option<&Value>) -> Result<String, ApiError> {
    match value {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str);
                match (kind, part.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(piece)) => text.push_str(piece),
                    (Some("text"), None) => {
                        return Err(ApiError::invalid(format!(
                            "a text part of 'messages[{index}].content' has no string 'text'"
                        )));
                    }
                    (Some(other), _) => {
                        return Err(ApiError::unsupported(format!(
                            "'messages[{index}].content' has a part of type '{other}': only text parts are supported"
                        )));
                    }
                    (None, _) => {
                        return Err(ApiError::invalid(format!(
                            "a part of 'messages[{index}].content' has no string 'type'"
                        )));
                    }
                }
            }
            Ok(text)
        }
        _ => Err(ApiError::invalid(format!(
            "'messages[{index}].content' must be a string or an array of text parts"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn format(messages: Value) -> Result<ChatPrompt, ApiError> {
        chat_prompt(Some(&messages), ModelArchitecture::BitNet)
    }

    #[test]
    fn roles_and_contents_reach_the_runtime_format() {
        let chat = format(json!([
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}], "name": "ada"},
            {"role": "assistant", "content": "Hi.", "tool_calls": [], "function_call": null},
            {"role": "user", "content": "Bye."}
        ]))
        .unwrap();
        assert_eq!(
            chat.prompt,
            "System: Be brief.<|eot_id|>User: Hello<|eot_id|>Assistant: Hi.<|eot_id|>User: Bye.<|eot_id|>Assistant: "
        );
        assert_eq!(chat.stops, ["<|eot_id|>", "<|end_of_text|>"]);
    }

    #[test]
    fn what_is_not_supported_is_refused() {
        let cases = [
            (json!([]), "invalid_value"),
            (json!("hi"), "invalid_value"),
            (json!([1]), "invalid_value"),
            (json!([{"content": "x"}]), "invalid_value"),
            (json!([{"role": "narrator", "content": "x"}]), "invalid_value"),
            (json!([{"role": "user"}]), "invalid_value"),
            (json!([{"role": "user", "content": null}]), "invalid_value"),
            (json!([{"role": "user", "content": [{"text": "x"}]}]), "invalid_value"),
            (json!([{"role": "user", "content": [{"type": "text"}]}]), "invalid_value"),
            (json!([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]), "unsupported_parameter"),
            (json!([{"role": "tool", "content": "x"}]), "unsupported_parameter"),
            (json!([{"role": "function", "content": "x"}]), "unsupported_parameter"),
            (json!([{"role": "assistant", "content": null, "tool_calls": [{"id": "1"}]}]), "unsupported_parameter"),
            (json!([{"role": "assistant", "content": "", "function_call": {"name": "f"}}]), "unsupported_parameter"),
        ];
        for (messages, code) in cases {
            let error = format(messages.clone()).expect_err(&messages.to_string());
            assert_eq!(error.code, code, "{messages}: {}", error.message);
            assert_eq!(error.status, 400);
        }
        assert!(chat_prompt(None, ModelArchitecture::BitNet).is_err());
    }
}
