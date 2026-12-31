//! The one place that decides how a chat becomes a prompt: which roles and contents of a request are accepted, which
//! format the prompt has and which sequences end an answer.

use crate::error::ApiError;
use crate::tools::{tool_dialect, ReasoningEffort, ToolChoice, ToolDialect, ToolSpec};
use quintrit_runtime::{default_chat_stop_sequences, format_chat_prompt, ChatMessage, ModelArchitecture};
use serde_json::{Map, Value};

/// A chat turned into the input of a generation.
#[derive(Debug)]
pub(crate) struct ChatPrompt {
    /// The text to continue.
    pub(crate) prompt: String,
    /// The stop sequences of the chat format; those of the request come on top.
    pub(crate) stops: Vec<String>,
    /// Whether the prompt ends with an unclosed `<think>\n` block.
    pub(crate) thinking_open: bool,
    /// Tool-call syntax expected from the model when tool parsing is active.
    pub(crate) tool_dialect: Option<ToolDialect>,
}

/// Tool and reasoning options for [`chat_prompt`].
pub(crate) struct ChatOptions<'a> {
    pub(crate) tools: &'a [ToolSpec],
    pub(crate) tool_choice: &'a ToolChoice,
    pub(crate) parallel_tool_calls: bool,
    pub(crate) thinking_open: bool,
    pub(crate) reasoning_effort: ReasoningEffort,
}

impl Default for ChatOptions<'_> {
    fn default() -> Self {
        Self {
            tools: &[],
            tool_choice: &ToolChoice::None,
            parallel_tool_calls: true,
            thinking_open: false,
            reasoning_effort: ReasoningEffort::None,
        }
    }
}

/// One validated message from the request history.
struct HistoryMessage {
    role: &'static str,
    content: String,
    reasoning_content: Option<String>,
    tool_calls: Vec<HistoryToolCall>,
}

struct HistoryToolCall {
    name: String,
    /// Parsed JSON object of arguments (empty object when omitted).
    arguments: Map<String, Value>,
}

/// Checks the `messages` of a request and formats them for a model of architecture `arch`.
pub(crate) fn chat_prompt(
    messages: Option<&Value>,
    arch: ModelArchitecture,
    options: &ChatOptions<'_>,
) -> Result<ChatPrompt, ApiError> {
    let items = match messages {
        Some(Value::Array(items)) if !items.is_empty() => items,
        _ => return Err(ApiError::invalid("'messages' must be a non-empty array")),
    };
    let dialect = tool_dialect(arch);
    let history = items
        .iter()
        .enumerate()
        .map(|(i, item)| parse_message(i, item, dialect.is_some()))
        .collect::<Result<Vec<_>, _>>()?;

    let stops: Vec<String> = default_chat_stop_sequences(arch).iter().map(|s| s.to_string()).collect();
    let use_tool_format = dialect.is_some()
        && (!options.tools.is_empty()
            || options.thinking_open
            || history.iter().any(|m| m.role == "tool" || !m.tool_calls.is_empty() || m.reasoning_content.is_some()));

    if !use_tool_format {
        let plain: Vec<ChatMessage> = history
            .into_iter()
            .map(|m| ChatMessage { role: m.role.to_string(), content: m.content, name: None })
            .collect();
        return Ok(ChatPrompt {
            prompt: format_chat_prompt(&plain, arch),
            stops,
            thinking_open: false,
            tool_dialect: None,
        });
    }

    let dialect = dialect.expect("use_tool_format requires a tool-capable architecture");
    let prompt = format_chatml_with_tools(&history, arch, dialect, options);
    Ok(ChatPrompt {
        prompt,
        stops,
        thinking_open: options.thinking_open,
        tool_dialect: Some(dialect),
    })
}

fn parse_message(index: usize, value: &Value, supports_tools: bool) -> Result<HistoryMessage, ApiError> {
    let Value::Object(fields) = value else {
        return Err(ApiError::invalid(format!("'messages[{index}]' must be an object")));
    };
    if fields.get("function_call").is_some_and(|v| !v.is_null()) {
        return Err(ApiError::unsupported(format!(
            "'messages[{index}]' contains legacy 'function_call': use 'tool_calls' instead"
        )));
    }
    let role = match fields.get("role").and_then(Value::as_str) {
        Some("system" | "developer") => "system",
        Some("user") => "user",
        Some("assistant") => "assistant",
        Some("tool") => {
            if !supports_tools {
                return Err(ApiError::unsupported(format!(
                    "'messages[{index}]' has role 'tool': tool calling is not supported for this model architecture"
                )));
            }
            "tool"
        }
        Some("function") => {
            return Err(ApiError::unsupported(format!(
                "'messages[{index}]' has legacy role 'function': use role 'tool' instead"
            )));
        }
        Some(other) => {
            return Err(ApiError::invalid(format!(
                "'messages[{index}].role' must be system, developer, user, assistant or tool, not '{other}'"
            )));
        }
        None => return Err(ApiError::invalid(format!("'messages[{index}].role' must be a string"))),
    };

    let tool_calls = parse_history_tool_calls(index, fields, supports_tools)?;
    if !tool_calls.is_empty() && role != "assistant" {
        return Err(ApiError::invalid(format!("'messages[{index}].tool_calls' is only allowed on assistant messages")));
    }
    let reasoning_content = match fields.get("reasoning_content").filter(|v| !v.is_null()) {
        None => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err(ApiError::invalid(format!("'messages[{index}].reasoning_content' must be a string"))),
    };

    let content = match fields.get("content") {
        // OpenAI allows `content: null` on assistant messages that carry tool calls or reasoning content.
        None | Some(Value::Null) if role == "assistant" && (!tool_calls.is_empty() || reasoning_content.is_some()) => {
            String::new()
        }
        other => parse_content(index, other)?,
    };

    Ok(HistoryMessage { role, content, reasoning_content, tool_calls })
}

fn parse_history_tool_calls(
    index: usize,
    fields: &Map<String, Value>,
    supports_tools: bool,
) -> Result<Vec<HistoryToolCall>, ApiError> {
    let Some(value) = fields.get("tool_calls").filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let Some(items) = value.as_array() else {
        return Err(ApiError::invalid(format!("'messages[{index}].tool_calls' must be an array")));
    };
    if items.is_empty() {
        return Ok(Vec::new());
    }
    if !supports_tools {
        return Err(ApiError::unsupported(format!(
            "'messages[{index}]' contains a tool call: tool calling is not supported for this model architecture"
        )));
    }
    let mut calls = Vec::with_capacity(items.len());
    for (j, item) in items.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(ApiError::invalid(format!("'messages[{index}].tool_calls[{j}]' must be an object")));
        };
        let func = obj.get("function").and_then(Value::as_object).unwrap_or(obj);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            return Err(ApiError::invalid(format!(
                "'messages[{index}].tool_calls[{j}].function.name' must be a string"
            )));
        };
        let arguments = match func.get("arguments").filter(|v| !v.is_null()) {
            None => Map::new(),
            Some(Value::Object(map)) => map.clone(),
            Some(Value::String(s)) if s.trim().is_empty() => Map::new(),
            Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
                Ok(Value::Object(map)) => map,
                _ => {
                    return Err(ApiError::invalid(format!(
                        "'messages[{index}].tool_calls[{j}].function.arguments' must be a JSON object string"
                    )));
                }
            },
            Some(_) => {
                return Err(ApiError::invalid(format!(
                    "'messages[{index}].tool_calls[{j}].function.arguments' must be a JSON object or string"
                )));
            }
        };
        calls.push(HistoryToolCall { name: name.to_string(), arguments });
    }
    Ok(calls)
}

/// The text of a content: a string, or an array of text parts, which are joined as they are.
fn parse_content(index: usize, value: Option<&Value>) -> Result<String, ApiError> {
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

/// Formats a ChatML conversation for `Qwen35`, `NemotronHMoe`, and `Qwen3` following their built-in GGUF templates.
fn format_chatml_with_tools(
    messages: &[HistoryMessage],
    arch: ModelArchitecture,
    dialect: ToolDialect,
    options: &ChatOptions<'_>,
) -> String {
    let mut prompt = String::new();
    let active_tools = if *options.tool_choice == ToolChoice::None { &[] } else { options.tools };

    let reasoning_instruction = if arch == ModelArchitecture::Qwen35 && options.thinking_open {
        match options.reasoning_effort {
            ReasoningEffort::XHigh => {
                "Reasoning effort is set to xhigh. Please think carefully through the task, validate key \
                 assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity \
                 in the final answer."
            }
            ReasoningEffort::Low => {
                "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the \
                 conclusion without unnecessary elaboration."
            }
            _ => "",
        }
    } else {
        ""
    };

    let first_system = messages.first().filter(|m| m.role == "system").map(|m| m.content.trim()).unwrap_or("");
    let has_system_block = !first_system.is_empty() || !active_tools.is_empty() || !reasoning_instruction.is_empty();

    if has_system_block {
        prompt.push_str("<|im_start|>system\n");
        let mut wrote_section = false;
        if !reasoning_instruction.is_empty() {
            prompt.push_str(reasoning_instruction);
            wrote_section = true;
        }
        if !active_tools.is_empty() {
            if wrote_section {
                prompt.push_str("\n\n");
            }
            append_tools_section(
                &mut prompt,
                arch,
                dialect,
                active_tools,
                options.tool_choice,
                options.parallel_tool_calls,
            );
            wrote_section = true;
        }
        if !first_system.is_empty() {
            if wrote_section {
                prompt.push_str("\n\n");
            }
            prompt.push_str(first_system);
        }
        prompt.push_str("<|im_end|>\n");
    }

    // Find the last real user query (not a synthetic `<tool_response>` message).
    let last_query_index = messages
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| {
            if m.role != "user" {
                return false;
            }
            let t = m.content.trim();
            !(t.starts_with("<tool_response>") && t.ends_with("</tool_response>"))
        })
        .map_or(messages.len().saturating_sub(1), |(i, _)| i);

    let mut i = 0;
    while i < messages.len() {
        let msg = &messages[i];
        match msg.role {
            "system" => {
                if i > 0 {
                    prompt.push_str("<|im_start|>system\n");
                    prompt.push_str(msg.content.trim());
                    prompt.push_str("<|im_end|>\n");
                }
            }
            "user" => {
                prompt.push_str("<|im_start|>user\n");
                prompt.push_str(msg.content.trim());
                prompt.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let (reasoning, body) = extract_history_thinking(msg);
                let preserve = i > last_query_index;
                prompt.push_str("<|im_start|>assistant\n");
                if preserve && !reasoning.is_empty() {
                    prompt.push_str("<think>\n");
                    prompt.push_str(reasoning);
                    prompt.push_str("\n</think>\n\n");
                }
                prompt.push_str(body);
                for (k, call) in msg.tool_calls.iter().enumerate() {
                    if (k == 0 && !body.trim().is_empty()) || k > 0 {
                        prompt.push_str("\n\n");
                    }
                    append_history_tool_call(&mut prompt, dialect, call);
                }
                prompt.push_str("<|im_end|>\n");
            }
            "tool" => {
                prompt.push_str("<|im_start|>user");
                while i < messages.len() && messages[i].role == "tool" {
                    prompt.push_str("\n<tool_response>\n");
                    prompt.push_str(messages[i].content.trim());
                    prompt.push_str("\n</tool_response>");
                    i += 1;
                }
                prompt.push_str("<|im_end|>\n");
                continue;
            }
            _ => unreachable!("validated role"),
        }
        i += 1;
    }

    prompt.push_str("<|im_start|>assistant\n");
    if options.thinking_open {
        prompt.push_str("<think>\n");
    } else if arch == ModelArchitecture::NemotronHMoe {
        // Nemotron-H's GGUF chat template closes thinking directly without newlines.
        prompt.push_str("<think></think>");
    } else {
        prompt.push_str("<think>\n\n</think>\n\n");
    }
    prompt
}

fn append_tools_section(
    prompt: &mut String,
    arch: ModelArchitecture,
    dialect: ToolDialect,
    tools: &[ToolSpec],
    tool_choice: &ToolChoice,
    parallel_tool_calls: bool,
) {
    match dialect {
        ToolDialect::Xml => {
            prompt.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            if arch == ModelArchitecture::NemotronHMoe {
                for tool in tools {
                    append_nemotron_xml_tool(prompt, tool);
                }
            } else {
                for tool in tools {
                    prompt.push('\n');
                    prompt.push_str(&serde_json::to_string(&tool.to_openai_json()).expect("tool serializes to JSON"));
                }
            }
            prompt.push_str(
                "\n</tools>\n\n\
                 If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
                 <tool_call>\n\
                 <function=example_function_name>\n\
                 <parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
                 <parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
                 </function>\n\
                 </tool_call>\n\n\
                 <IMPORTANT>\nReminder:\n\
                 - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
                 - Required parameters MUST be specified\n\
                 - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
                 - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
                 </IMPORTANT>",
            );
        }
        ToolDialect::Json => {
            prompt.push_str(
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
                 You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
            );
            for tool in tools {
                prompt.push('\n');
                prompt.push_str(&serde_json::to_string(&tool.to_openai_json()).expect("tool serializes to JSON"));
            }
            prompt.push_str(
                "\n</tools>\n\nFor each function call, return a json object with function name and arguments \
                 within <tool_call></tool_call> XML tags:\n<tool_call>\n\
                 {\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
            );
        }
    }
    match tool_choice {
        ToolChoice::Required => {
            prompt.push_str("\n\nYou MUST call at least one of the declared functions in your next reply.");
        }
        ToolChoice::Named(name) => {
            prompt.push_str(&format!("\n\nYou MUST call the function '{name}' in your next reply."));
        }
        ToolChoice::None | ToolChoice::Auto => {}
    }
    if !parallel_tool_calls {
        prompt.push_str("\n\nCall at most ONE function in your next reply.");
    }
}

/// Formats one tool definition in Nemotron's XML `<function>` schema.
fn append_nemotron_xml_tool(prompt: &mut String, tool: &ToolSpec) {
    prompt.push_str("\n<function>\n<name>");
    prompt.push_str(&tool.name);
    prompt.push_str("</name>");
    if let Some(desc) = &tool.description {
        prompt.push_str("\n<description>");
        prompt.push_str(desc.trim());
        prompt.push_str("</description>");
    }
    prompt.push_str("\n<parameters>");
    if let Some(params) = tool.parameters.as_ref().and_then(Value::as_object) {
        if let Some(props) = params.get("properties").and_then(Value::as_object) {
            for (name, fields) in props {
                prompt.push_str("\n<parameter>\n<name>");
                prompt.push_str(name);
                prompt.push_str("</name>");
                if let Some(t) = fields.get("type").and_then(Value::as_str) {
                    prompt.push_str("\n<type>");
                    prompt.push_str(t);
                    prompt.push_str("</type>");
                }
                if let Some(desc) = fields.get("description").and_then(Value::as_str) {
                    prompt.push_str("\n<description>");
                    prompt.push_str(desc.trim());
                    prompt.push_str("</description>");
                }
                if let Some(en) = fields.get("enum") {
                    prompt.push_str("\n<enum>");
                    prompt.push_str(&serde_json::to_string(en).unwrap_or_default());
                    prompt.push_str("</enum>");
                }
                prompt.push_str("\n</parameter>");
            }
        }
        if let Some(req) = params.get("required") {
            prompt.push_str("\n<required>");
            prompt.push_str(&serde_json::to_string(req).unwrap_or_default());
            prompt.push_str("</required>");
        }
    }
    prompt.push_str("\n</parameters>\n</function>");
}

fn append_history_tool_call(prompt: &mut String, dialect: ToolDialect, call: &HistoryToolCall) {
    match dialect {
        ToolDialect::Xml => {
            prompt.push_str("<tool_call>\n<function=");
            prompt.push_str(&call.name);
            prompt.push_str(">\n");
            for (key, value) in &call.arguments {
                prompt.push_str("<parameter=");
                prompt.push_str(key);
                prompt.push_str(">\n");
                match value {
                    Value::String(s) => prompt.push_str(s),
                    other => prompt.push_str(&serde_json::to_string(other).unwrap_or_default()),
                }
                prompt.push_str("\n</parameter>\n");
            }
            prompt.push_str("</function>\n</tool_call>");
        }
        ToolDialect::Json => {
            prompt.push_str("<tool_call>\n{\"name\": ");
            prompt.push_str(&serde_json::to_string(&call.name).unwrap_or_default());
            prompt.push_str(", \"arguments\": ");
            prompt.push_str(&serde_json::to_string(&Value::Object(call.arguments.clone())).unwrap_or_default());
            prompt.push_str("}\n</tool_call>");
        }
    }
}

fn extract_history_thinking(msg: &HistoryMessage) -> (&str, &str) {
    if let Some(reasoning) = &msg.reasoning_content {
        return (reasoning.trim(), msg.content.trim());
    }
    let content = msg.content.trim();
    if let Some(end) = content.find("</think>") {
        let before = &content[..end];
        let reasoning = before.rsplit("<think>").next().unwrap_or(before).trim();
        let body = content[end + "</think>".len()..].trim();
        (reasoning, body)
    } else {
        ("", content)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::parse_tools;
    use serde_json::json;

    fn format(messages: Value) -> Result<ChatPrompt, ApiError> {
        chat_prompt(Some(&messages), ModelArchitecture::BitNet, &ChatOptions::default())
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
        assert!(chat_prompt(None, ModelArchitecture::BitNet, &ChatOptions::default()).is_err());
    }

    #[test]
    fn qwen35_formats_tools_thinking_and_grouped_tool_responses() {
        let tools = parse_tools(Some(&json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }])))
        .unwrap();
        let messages = json!([
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Weather in Prague?"},
            {
                "role": "assistant",
                "content": null,
                "reasoning_content": "I should call get_weather.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Prague\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "20C sunny"}
        ]);
        let opts = ChatOptions {
            tools: &tools,
            tool_choice: &ToolChoice::Auto,
            parallel_tool_calls: true,
            thinking_open: true,
            reasoning_effort: ReasoningEffort::XHigh,
        };
        let chat = chat_prompt(Some(&messages), ModelArchitecture::Qwen35, &opts).unwrap();
        assert!(chat.thinking_open);
        assert_eq!(chat.tool_dialect, Some(ToolDialect::Xml));
        assert!(chat.prompt.contains("Reasoning effort is set to xhigh."));
        assert!(chat.prompt.contains("<tools>\n{\"function\":"));
        assert!(chat.prompt.contains("<think>\nI should call get_weather.\n</think>"));
        assert!(chat.prompt.contains("<tool_call>\n<function=get_weather>\n<parameter=city>\nPrague\n</parameter>\n</function>\n</tool_call>"));
        assert!(chat.prompt.contains("<|im_start|>user\n<tool_response>\n20C sunny\n</tool_response><|im_end|>\n"));
        assert!(chat.prompt.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn nemotron_uses_xml_tool_declarations() {
        let tools = parse_tools(Some(&json!([{
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Ping host",
                "parameters": {
                    "type": "object",
                    "properties": {"host": {"type": "string", "description": "Hostname"}},
                    "required": ["host"]
                }
            }
        }])))
        .unwrap();
        let messages = json!([{"role": "user", "content": "Ping example.com"}]);
        let opts = ChatOptions {
            tools: &tools,
            tool_choice: &ToolChoice::Auto,
            parallel_tool_calls: true,
            thinking_open: true,
            reasoning_effort: ReasoningEffort::Medium,
        };
        let chat = chat_prompt(Some(&messages), ModelArchitecture::NemotronHMoe, &opts).unwrap();
        assert!(chat.prompt.contains("<function>\n<name>ping</name>"));
        assert!(chat.prompt.contains("<description>Ping host</description>"));
        assert!(chat.prompt.contains("<required>[\"host\"]</required>"));
    }

    #[test]
    fn qwen3_uses_json_tool_calls_in_history() {
        let tools = parse_tools(Some(&json!([{
            "type": "function",
            "function": {"name": "add", "parameters": {"type": "object"}}
        }])))
        .unwrap();
        let messages = json!([
            {"role": "user", "content": "Add 2+3"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "add", "arguments": "{\"a\":2,\"b\":3}"}}]
            },
            {"role": "tool", "content": "5"}
        ]);
        let opts = ChatOptions {
            tools: &tools,
            tool_choice: &ToolChoice::Auto,
            parallel_tool_calls: true,
            thinking_open: false,
            reasoning_effort: ReasoningEffort::None,
        };
        let chat = chat_prompt(Some(&messages), ModelArchitecture::Qwen3, &opts).unwrap();
        assert_eq!(chat.tool_dialect, Some(ToolDialect::Json));
        assert!(chat.prompt.contains("<tool_call>\n{\"name\": \"add\", \"arguments\": {\"a\":2,\"b\":3}}\n</tool_call>"));
        assert!(chat.prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }
}
