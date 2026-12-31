//! Tool calling and reasoning (`<think>...</think>`) support: request schemas, argument coercion, non-streaming
//! parser, and streaming state machine.
//!
//! No Jinja templates are evaluated at runtime. Instead, each supported architecture uses its built-in prompt format
//! and output dialect:
//! - [`ModelArchitecture::Qwen35`] and [`ModelArchitecture::NemotronHMoe`]: XML `<tool_call><function=NAME>
//!   <parameter=KEY>VALUE</parameter></function></tool_call>`.
//! - [`ModelArchitecture::Qwen3`]: JSON `<tool_call>{"name": "...", "arguments": {...}}</tool_call>`.

use crate::error::ApiError;
use quintrit_runtime::{FinishReason, ModelArchitecture};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// Largest number of tools accepted in a single request.
pub const MAX_TOOLS: usize = 256;
/// Longest function name accepted in a tool definition or tool call.
const MAX_FUNCTION_NAME_BYTES: usize = 128;

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";
const FUNC_OPEN_PREFIX: &str = "<function=";
const FUNC_CLOSE: &str = "</function>";
const PARAM_OPEN_PREFIX: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";

/// Output syntax for tool calls emitted by a model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ToolDialect {
    /// `<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>`
    Xml,
    /// `<tool_call>\n{"name": "name", "arguments": {...}}\n</tool_call>`
    Json,
}

/// Returns whether a model architecture has built-in tool-calling prompt and parser support.
pub(crate) fn tool_dialect(arch: ModelArchitecture) -> Option<ToolDialect> {
    match arch {
        ModelArchitecture::Qwen35 | ModelArchitecture::NemotronHMoe => Some(ToolDialect::Xml),
        ModelArchitecture::Qwen3 => Some(ToolDialect::Json),
        _ => None,
    }
}

/// A validated function tool definition from the request.
#[derive(Debug, Clone)]
pub(crate) struct ToolSpec {
    pub(crate) name: String,
    pub(crate) description: Option<String>,
    pub(crate) parameters: Option<Value>,
}

impl ToolSpec {
    /// Returns the raw JSON schema object of parameter `key` under `parameters.properties`, if declared.
    fn property_schema(&self, key: &str) -> Option<&Value> {
        self.parameters.as_ref()?.get("properties")?.get(key)
    }

    /// Serializes the tool as the OpenAI `{"type":"function","function":{...}}` object expected by Qwen templates.
    pub(crate) fn to_openai_json(&self) -> Value {
        let mut func = Map::new();
        func.insert("name".to_string(), Value::String(self.name.clone()));
        if let Some(desc) = &self.description {
            func.insert("description".to_string(), Value::String(desc.clone()));
        }
        if let Some(params) = &self.parameters {
            func.insert("parameters".to_string(), params.clone());
        }
        let mut outer = Map::new();
        outer.insert("type".to_string(), Value::String("function".to_string()));
        outer.insert("function".to_string(), Value::Object(func));
        Value::Object(outer)
    }
}

/// How the client constrains the model's choice of tool.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

/// Reasoning intensity requested by the client.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
    XHigh,
}

/// A parsed tool call ready to be returned in the OpenAI response format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedToolCall {
    pub(crate) name: String,
    /// Valid JSON object string (e.g. `{"city":"Prague","days":3}`).
    pub(crate) arguments: String,
}

/// A complete non-streaming output split into reasoning, visible text, and tool calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedOutput {
    pub(crate) reasoning_content: Option<String>,
    pub(crate) content: Option<String>,
    pub(crate) tool_calls: Vec<ParsedToolCall>,
}

/// Default policy for `<think>...</think>` reasoning blocks when a request does not specify one explicitly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ThinkingMode {
    /// Off for plain chat, on when active tools are supplied.
    #[default]
    Auto,
    /// On whenever the model architecture supports it, unless the client explicitly disables it.
    On,
    /// Off unless the client explicitly enables it.
    Off,
}

/// Checks whether a function name matches `[a-zA-Z0-9_.-]{1,128}`.
///
/// Dots are allowed because IDE/MCP clients commonly namespace tool names (e.g. `mcp.read_file`).
pub(crate) fn is_valid_function_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_FUNCTION_NAME_BYTES
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Validates and parses the `tools` field of a request.
pub(crate) fn parse_tools(value: Option<&Value>) -> Result<Vec<ToolSpec>, ApiError> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let Some(items) = value.as_array() else {
        return Err(ApiError::invalid("'tools' must be an array"));
    };
    if items.len() > MAX_TOOLS {
        return Err(ApiError::invalid(format!("at most {MAX_TOOLS} tools are accepted")));
    }
    let mut specs = Vec::with_capacity(items.len());
    let mut seen = HashMap::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(ApiError::invalid(format!("'tools[{i}]' must be an object")));
        };
        if obj.get("type").and_then(Value::as_str) != Some("function") {
            return Err(ApiError::unsupported(format!("'tools[{i}].type' must be 'function'")));
        }
        let Some(func) = obj.get("function").and_then(Value::as_object) else {
            return Err(ApiError::invalid(format!("'tools[{i}].function' must be an object")));
        };
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            return Err(ApiError::invalid(format!("'tools[{i}].function.name' must be a string")));
        };
        if !is_valid_function_name(name) {
            return Err(ApiError::invalid(format!(
                "'tools[{i}].function.name' must be 1..={MAX_FUNCTION_NAME_BYTES} ASCII letters, digits, '_', '-' or '.'"
            )));
        }
        if seen.insert(name.to_string(), ()).is_some() {
            return Err(ApiError::invalid(format!("duplicate tool name '{name}'")));
        }
        let description = match func.get("description").filter(|v| !v.is_null()) {
            None => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(_) => return Err(ApiError::invalid(format!("'tools[{i}].function.description' must be a string"))),
        };
        let parameters = match func.get("parameters").filter(|v| !v.is_null()) {
            None => None,
            Some(v @ Value::Object(_)) => Some(v.clone()),
            Some(_) => return Err(ApiError::invalid(format!("'tools[{i}].function.parameters' must be an object"))),
        };
        specs.push(ToolSpec { name: name.to_string(), description, parameters });
    }
    Ok(specs)
}

/// Validates and parses the `tool_choice` field against the declared `tools`.
pub(crate) fn parse_tool_choice(value: Option<&Value>, tools: &[ToolSpec]) -> Result<ToolChoice, ApiError> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(if tools.is_empty() { ToolChoice::None } else { ToolChoice::Auto });
    };
    match value {
        Value::String(s) => match s.as_str() {
            "none" => Ok(ToolChoice::None),
            "auto" => Ok(if tools.is_empty() { ToolChoice::None } else { ToolChoice::Auto }),
            "required" => {
                if tools.is_empty() {
                    return Err(ApiError::invalid("'tool_choice: \"required\"' requires non-empty 'tools'"));
                }
                Ok(ToolChoice::Required)
            }
            other => Err(ApiError::invalid(format!(
                "'tool_choice' must be 'none', 'auto', 'required', or a function object, not '{other}'"
            ))),
        },
        Value::Object(obj) => {
            if obj.get("type").and_then(Value::as_str) != Some("function") {
                return Err(ApiError::invalid("'tool_choice.type' must be 'function'"));
            }
            let Some(name) = obj.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) else {
                return Err(ApiError::invalid("'tool_choice.function.name' must be a string"));
            };
            if !tools.iter().any(|t| t.name == name) {
                return Err(ApiError::invalid(format!("'tool_choice' names unknown tool '{name}'")));
            }
            Ok(ToolChoice::Named(name.to_string()))
        }
        _ => Err(ApiError::invalid("'tool_choice' must be a string or an object")),
    }
}

/// Parses `reasoning_effort` if present.
///
/// Accepts OpenAI standard levels (`none`, `low`, `medium`, `high`, `xhigh`) plus common client aliases
/// (`minimal` mapped to `Low`, `max` mapped to `XHigh`).
pub(crate) fn parse_reasoning_effort(value: Option<&Value>) -> Result<Option<ReasoningEffort>, ApiError> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let Some(s) = value.as_str() else {
        return Err(ApiError::invalid("'reasoning_effort' must be a string"));
    };
    match s {
        "none" => Ok(Some(ReasoningEffort::None)),
        "minimal" | "low" => Ok(Some(ReasoningEffort::Low)),
        "medium" => Ok(Some(ReasoningEffort::Medium)),
        "high" => Ok(Some(ReasoningEffort::High)),
        "xhigh" | "max" => Ok(Some(ReasoningEffort::XHigh)),
        other => Err(ApiError::invalid(format!(
            "'reasoning_effort' must be 'none', 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max', not '{other}'"
        ))),
    }
}

/// Decides whether thinking should be opened in the prompt and what effort level to pass to templates that support it.
///
/// Explicit client fields (`enable_thinking`, `reasoning_effort`) always win over `default_mode`.
pub(crate) fn resolve_thinking(
    effort: Option<ReasoningEffort>,
    enable_thinking: Option<bool>,
    tools_active: bool,
    default_mode: ThinkingMode,
) -> (bool, ReasoningEffort) {
    if enable_thinking == Some(false) || effort == Some(ReasoningEffort::None) {
        return (false, ReasoningEffort::None);
    }
    if let Some(e) = effort {
        return (true, e);
    }
    if enable_thinking == Some(true) {
        return (true, ReasoningEffort::Medium);
    }
    match default_mode {
        ThinkingMode::On => (true, ReasoningEffort::Medium),
        ThinkingMode::Off => (false, ReasoningEffort::None),
        ThinkingMode::Auto if tools_active => (true, ReasoningEffort::Medium),
        ThinkingMode::Auto => (false, ReasoningEffort::None),
    }
}

/// Splits a raw assistant output (from a completed generation) into reasoning content, visible text, and tool calls.
///
/// If `thinking_open` is `true`, the prompt already ended with `<think>\n`, so everything up to `</think>` is treated
/// as `reasoning_content`. If `thinking_open` is `false`, a `<think>...</think>` block is still recognized if the
/// model emits one.
pub(crate) fn parse_output(
    raw: &str,
    finish_reason: FinishReason,
    thinking_open: bool,
    dialect: Option<ToolDialect>,
    tools: &[ToolSpec],
) -> ParsedOutput {
    let (reasoning, after_think) = split_thinking(raw, thinking_open);
    let mut tool_calls = Vec::new();
    let mut visible = String::new();

    if let Some(dialect) = dialect {
        let mut rest = after_think;
        while let Some(open_pos) = rest.find(TOOL_OPEN) {
            let before = &rest[..open_pos];
            if !before.trim().is_empty() {
                if !visible.is_empty() {
                    visible.push('\n');
                }
                visible.push_str(before.trim_end());
            }
            let after_open = &rest[open_pos + TOOL_OPEN.len()..];
            let Some(close_pos) = after_open.find(TOOL_CLOSE) else {
                // Truncated tool call (e.g. hit max_tokens). Keep as raw content rather than emitting broken JSON.
                if finish_reason == FinishReason::MaxTokens || finish_reason == FinishReason::ContextFull {
                    visible.push_str(&rest[open_pos..]);
                } else if let Some(call) = parse_tool_block(after_open, dialect, tools) {
                    tool_calls.push(call);
                } else {
                    visible.push_str(&rest[open_pos..]);
                }
                rest = "";
                break;
            };
            let block = &after_open[..close_pos];
            if let Some(call) = parse_tool_block(block, dialect, tools) {
                tool_calls.push(call);
            } else {
                visible.push_str(&rest[open_pos..open_pos + TOOL_OPEN.len() + close_pos + TOOL_CLOSE.len()]);
            }
            rest = &after_open[close_pos + TOOL_CLOSE.len()..];
        }
        if !rest.is_empty() {
            let trimmed = if tool_calls.is_empty() { rest } else { rest.trim() };
            if !trimmed.is_empty() {
                if !visible.is_empty() {
                    visible.push('\n');
                }
                visible.push_str(trimmed);
            }
        }
    } else {
        visible.push_str(after_think);
    }

    let reasoning_content = reasoning.map(|r| r.trim().to_string()).filter(|r| !r.is_empty());
    let content = if tool_calls.is_empty() {
        Some(visible)
    } else {
        let trimmed = visible.trim().to_string();
        (!trimmed.is_empty()).then_some(trimmed)
    };
    ParsedOutput { reasoning_content, content, tool_calls }
}

fn split_thinking(raw: &str, thinking_open: bool) -> (Option<&str>, &str) {
    if thinking_open {
        if let Some(pos) = raw.find(THINK_CLOSE) {
            let after = strip_after_think(&raw[pos + THINK_CLOSE.len()..]);
            (Some(&raw[..pos]), after)
        } else {
            // Generation ended while still inside `<think>` (e.g. truncated by max_tokens).
            (Some(raw), "")
        }
    } else if let Some(after_stray) = raw.trim_start().strip_prefix(THINK_CLOSE) {
        // Some models (e.g. Nemotron-H) occasionally emit a redundant leading `</think>` when thinking is off.
        (None, strip_after_think(after_stray))
    } else if let Some(start) = raw.find(THINK_OPEN)
        && raw[..start].trim().is_empty()
        && let Some(rel_end) = raw[start + THINK_OPEN.len()..].find(THINK_CLOSE)
    {
        let end = start + THINK_OPEN.len() + rel_end;
        let after = strip_after_think(&raw[end + THINK_CLOSE.len()..]);
        (Some(&raw[start + THINK_OPEN.len()..end]), after)
    } else {
        (None, raw)
    }
}

fn strip_after_think(s: &str) -> &str {
    s.strip_prefix("\n\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s)
}

fn parse_tool_block(block: &str, dialect: ToolDialect, tools: &[ToolSpec]) -> Option<ParsedToolCall> {
    match dialect {
        ToolDialect::Xml => parse_xml_tool_block(block, tools).or_else(|| parse_json_tool_block(block)),
        ToolDialect::Json => parse_json_tool_block(block).or_else(|| parse_xml_tool_block(block, tools)),
    }
}

fn parse_json_tool_block(block: &str) -> Option<ParsedToolCall> {
    let trimmed = block.trim();
    let value: Value = serde_json::from_str(trimmed).ok()?;
    let obj = value.as_object()?;
    let name = obj.get("name")?.as_str()?;
    if !is_valid_function_name(name) {
        return None;
    }
    let arguments = match obj.get("arguments") {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => {
            // Keep if it is already valid JSON, otherwise wrap nothing and reject invalid call.
            let parsed: Value = serde_json::from_str(s).ok()?;
            serde_json::to_string(&parsed).ok()?
        }
        Some(v) => serde_json::to_string(v).ok()?,
    };
    Some(ParsedToolCall { name: name.to_string(), arguments })
}

fn parse_xml_tool_block(block: &str, tools: &[ToolSpec]) -> Option<ParsedToolCall> {
    let start = block.find(FUNC_OPEN_PREFIX)?;
    let after_prefix = &block[start + FUNC_OPEN_PREFIX.len()..];
    let name_end = after_prefix.find('>')?;
    let name = after_prefix[..name_end].trim();
    if !is_valid_function_name(name) {
        return None;
    }
    let body_start = &after_prefix[name_end + 1..];
    let body = body_start.find(FUNC_CLOSE).map_or(body_start, |p| &body_start[..p]);
    let spec = tools.iter().find(|t| t.name == name);

    let mut args = Map::new();
    let mut rest = body;
    while let Some(p_start) = rest.find(PARAM_OPEN_PREFIX) {
        let after_p = &rest[p_start + PARAM_OPEN_PREFIX.len()..];
        let Some(p_name_end) = after_p.find('>') else {
            break;
        };
        let key = after_p[..p_name_end].trim();
        let val_start = &after_p[p_name_end + 1..];
        let Some(p_close) = val_start.find(PARAM_CLOSE) else {
            break;
        };
        let raw_val = strip_single_surrounding_newline(&val_start[..p_close]);
        let schema = spec.and_then(|s| s.property_schema(key));
        args.insert(key.to_string(), coerce_xml_param(raw_val, schema));
        rest = &val_start[p_close + PARAM_CLOSE.len()..];
    }
    let arguments = serde_json::to_string(&Value::Object(args)).ok()?;
    Some(ParsedToolCall { name: name.to_string(), arguments })
}

/// Strips at most one leading newline and one trailing newline added by the XML template around parameter values.
fn strip_single_surrounding_newline(s: &str) -> &str {
    let s = s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n')).unwrap_or(s);
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n')).unwrap_or(s)
}

/// Converts a raw XML parameter string into a typed JSON value using the tool's JSON schema when available.
fn coerce_xml_param(raw: &str, schema: Option<&Value>) -> Value {
    let declared_type = schema.and_then(|s| s.get("type")).and_then(|t| {
        if let Some(name) = t.as_str() {
            Some(name)
        } else if let Some(arr) = t.as_array() {
            // Nullable union like ["integer", "null"]: pick the first non-null type.
            arr.iter().filter_map(Value::as_str).find(|&name| name != "null")
        } else {
            None
        }
    });
    match declared_type {
        Some("integer") => {
            if let Ok(n) = raw.trim().parse::<i64>() {
                return Value::Number(n.into());
            }
        }
        Some("number") => {
            if let Ok(f) = raw.trim().parse::<f64>()
                && let Some(n) = serde_json::Number::from_f64(f)
            {
                return Value::Number(n);
            }
        }
        Some("boolean") => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("true") {
                return Value::Bool(true);
            } else if trimmed.eq_ignore_ascii_case("false") {
                return Value::Bool(false);
            }
        }
        Some("null") => {
            if raw.trim() == "null" {
                return Value::Null;
            }
        }
        Some("object" | "array") => {
            if let Ok(v) = serde_json::from_str::<Value>(raw.trim()) {
                return v;
            }
        }
        Some("string") => return Value::String(raw.to_string()),
        _ => {}
    }
    Value::String(raw.to_string())
}

// =====================================================================================================================
// Streaming parser state machine
// =====================================================================================================================

/// Events produced incrementally by [`StreamParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StreamPiece {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamState {
    /// Inside `<think>...</think>`.
    Thinking,
    /// Eating the optional newline(s) right after `</think>`.
    AfterThinkNewlines,
    /// Normal visible assistant text.
    Content,
    /// Buffering a `<tool_call>...</tool_call>` block until it closes.
    ToolCall,
}

/// Incremental parser for SSE streaming that never leaks raw `</think>` or `<tool_call>` tags into `delta.content`.
pub(crate) struct StreamParser {
    state: StreamState,
    dialect: Option<ToolDialect>,
    tools: Vec<ToolSpec>,
    buffer: String,
    saw_tool_call: bool,
    at_start: bool,
}

impl StreamParser {
    pub(crate) fn new(thinking_open: bool, dialect: Option<ToolDialect>, tools: Vec<ToolSpec>) -> Self {
        Self {
            state: if thinking_open { StreamState::Thinking } else { StreamState::Content },
            dialect,
            tools,
            buffer: String::new(),
            saw_tool_call: false,
            at_start: !thinking_open,
        }
    }

    pub(crate) fn saw_tool_call(&self) -> bool {
        self.saw_tool_call
    }

    /// Feeds one chunk of generated text and returns every piece that is now safe to emit.
    pub(crate) fn push(&mut self, piece: &str) -> Vec<StreamPiece> {
        self.buffer.push_str(piece);
        let mut out = Vec::new();
        self.drain(&mut out, false, FinishReason::EndOfSequence);
        out
    }

    /// Flushes any remaining buffered text when generation ends.
    pub(crate) fn finish(&mut self, finish_reason: FinishReason) -> Vec<StreamPiece> {
        let mut out = Vec::new();
        self.drain(&mut out, true, finish_reason);
        out
    }

    fn drain(&mut self, out: &mut Vec<StreamPiece>, eof: bool, finish_reason: FinishReason) {
        loop {
            match self.state {
                StreamState::Thinking => {
                    if let Some(pos) = self.buffer.find(THINK_CLOSE) {
                        if pos > 0 {
                            out.push(StreamPiece::Reasoning(self.buffer[..pos].to_string()));
                        }
                        self.buffer.drain(..pos + THINK_CLOSE.len());
                        self.state = StreamState::AfterThinkNewlines;
                    } else if eof {
                        if !self.buffer.is_empty() {
                            out.push(StreamPiece::Reasoning(std::mem::take(&mut self.buffer)));
                        }
                        break;
                    } else {
                        let hold = pending_prefix_len(&self.buffer, THINK_CLOSE);
                        let safe = self.buffer.len() - hold;
                        if safe > 0 {
                            out.push(StreamPiece::Reasoning(self.buffer[..safe].to_string()));
                            self.buffer.drain(..safe);
                        }
                        break;
                    }
                }
                StreamState::AfterThinkNewlines => {
                    if self.buffer.starts_with("\n\n") {
                        self.buffer.drain(..2);
                        self.state = StreamState::Content;
                    } else if self.buffer.starts_with('\n') {
                        if self.buffer.len() == 1 && !eof {
                            break;
                        }
                        self.buffer.drain(..1);
                        self.state = StreamState::Content;
                    } else if self.buffer.is_empty() && !eof {
                        break;
                    } else {
                        self.state = StreamState::Content;
                    }
                }
                StreamState::Content => {
                    if self.at_start {
                        if let Some(rest) = self.buffer.strip_prefix(THINK_CLOSE) {
                            let rest = rest.to_string();
                            self.buffer = rest;
                            self.at_start = false;
                            self.state = StreamState::AfterThinkNewlines;
                            continue;
                        }
                        if !eof && self.buffer.len() < THINK_CLOSE.len() && THINK_CLOSE.starts_with(&self.buffer) {
                            break;
                        }
                        self.at_start = false;
                    }
                    if self.dialect.is_none() {
                        if !self.buffer.is_empty() {
                            out.push(StreamPiece::Content(std::mem::take(&mut self.buffer)));
                        }
                        break;
                    }
                    if let Some(pos) = self.buffer.find(TOOL_OPEN) {
                        let before = &self.buffer[..pos];
                        if !before.trim().is_empty() {
                            out.push(StreamPiece::Content(before.to_string()));
                        }
                        self.buffer.drain(..pos + TOOL_OPEN.len());
                        self.state = StreamState::ToolCall;
                    } else if eof {
                        if !self.buffer.is_empty() && !(self.saw_tool_call && self.buffer.trim().is_empty()) {
                            out.push(StreamPiece::Content(std::mem::take(&mut self.buffer)));
                        } else {
                            self.buffer.clear();
                        }
                        break;
                    } else {
                        let hold = pending_prefix_len(&self.buffer, TOOL_OPEN);
                        let safe = self.buffer.len() - hold;
                        if safe > 0 {
                            let emit = &self.buffer[..safe];
                            // Avoid emitting lone whitespace between consecutive tool calls.
                            if !(self.saw_tool_call && emit.trim().is_empty()) {
                                out.push(StreamPiece::Content(emit.to_string()));
                                self.buffer.drain(..safe);
                            } else {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                StreamState::ToolCall => {
                    let Some(dialect) = self.dialect else {
                        self.state = StreamState::Content;
                        continue;
                    };
                    if let Some(pos) = self.buffer.find(TOOL_CLOSE) {
                        let block = self.buffer[..pos].to_string();
                        self.buffer.drain(..pos + TOOL_CLOSE.len());
                        if let Some(call) = parse_tool_block(&block, dialect, &self.tools) {
                            self.saw_tool_call = true;
                            out.push(StreamPiece::ToolCall(call));
                        } else {
                            out.push(StreamPiece::Content(format!("{TOOL_OPEN}{block}{TOOL_CLOSE}")));
                        }
                        self.state = StreamState::Content;
                    } else if eof {
                        let block = std::mem::take(&mut self.buffer);
                        let truncated = matches!(finish_reason, FinishReason::MaxTokens | FinishReason::ContextFull);
                        if !truncated
                            && let Some(call) = parse_tool_block(&block, dialect, &self.tools)
                        {
                            self.saw_tool_call = true;
                            out.push(StreamPiece::ToolCall(call));
                        } else if !block.is_empty() {
                            out.push(StreamPiece::Content(format!("{TOOL_OPEN}{block}")));
                        }
                        break;
                    } else {
                        break;
                    }
                }
            }
        }
    }
}

/// Returns the length in bytes of the longest suffix of `text` that is a proper prefix of `tag`.
fn pending_prefix_len(text: &str, tag: &str) -> usize {
    let max_len = text.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = text.len() - len;
        if text.is_char_boundary(start) && tag.starts_with(&text[start..]) {
            return len;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_tools() -> Vec<ToolSpec> {
        parse_tools(Some(&json!([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"},
                            "unit_temp": {"type": "number"},
                            "metric": {"type": "boolean"},
                            "tags": {"type": "array"}
                        },
                        "required": ["city"]
                    }
                }
            }
        ])))
        .unwrap()
    }

    #[test]
    fn validates_tools_and_tool_choice() {
        let tools = sample_tools();
        assert_eq!(tools.len(), 1);
        assert_eq!(parse_tool_choice(None, &tools).unwrap(), ToolChoice::Auto);
        assert_eq!(parse_tool_choice(Some(&json!("required")), &tools).unwrap(), ToolChoice::Required);
        assert_eq!(parse_tool_choice(Some(&json!("none")), &tools).unwrap(), ToolChoice::None);
        assert_eq!(
            parse_tool_choice(Some(&json!({"type": "function", "function": {"name": "get_weather"}})), &tools).unwrap(),
            ToolChoice::Named("get_weather".to_string())
        );
        assert!(parse_tool_choice(Some(&json!("required")), &[]).is_err());
        assert!(parse_tool_choice(
            Some(&json!({"type": "function", "function": {"name": "missing"}})),
            &tools
        )
        .is_err());
        assert!(parse_tools(Some(&json!([{"type": "function", "function": {"name": "bad name!"}}]))).is_err());
    }

    #[test]
    fn parses_xml_tool_calls_with_schema_coercion() {
        let tools = sample_tools();
        let raw = "Thinking carefully.\n</think>\n\n<tool_call>\n<function=get_weather>\n\
                   <parameter=city>\nPrague\n</parameter>\n\
                   <parameter=days>\n3\n</parameter>\n\
                   <parameter=unit_temp>\n21.5\n</parameter>\n\
                   <parameter=metric>\nTrue\n</parameter>\n\
                   <parameter=tags>\n[\"a\",\"b\"]\n</parameter>\n\
                   </function>\n</tool_call>";
        let parsed = parse_output(raw, FinishReason::EndOfSequence, true, Some(ToolDialect::Xml), &tools);
        assert_eq!(parsed.reasoning_content.as_deref(), Some("Thinking carefully."));
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args, json!({"city": "Prague", "days": 3, "unit_temp": 21.5, "metric": true, "tags": ["a", "b"]}));
    }

    #[test]
    fn parses_json_tool_calls_and_parallel_calls() {
        let raw = "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Brno\"}}\n</tool_call>\n\
                   <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Ostrava\"}}\n</tool_call>";
        let parsed = parse_output(raw, FinishReason::EndOfSequence, false, Some(ToolDialect::Json), &sample_tools());
        assert_eq!(parsed.reasoning_content, None);
        assert_eq!(parsed.content.as_deref(), Some("Let me check."));
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].arguments, "{\"city\":\"Brno\"}");
        assert_eq!(parsed.tool_calls[1].arguments, "{\"city\":\"Ostrava\"}");
    }

    #[test]
    fn truncated_tool_call_falls_back_to_content() {
        let raw = "<tool_call>\n<function=get_weather>\n<parameter=city>\nPra";
        let parsed = parse_output(raw, FinishReason::MaxTokens, false, Some(ToolDialect::Xml), &sample_tools());
        assert!(parsed.tool_calls.is_empty());
        assert!(parsed.content.unwrap().contains("<tool_call>"));
    }

    #[test]
    fn stream_parser_handles_byte_by_byte_splits() {
        let tools = sample_tools();
        let raw = "Need weather.</think>\n\nChecking now.\n<tool_call>\n<function=get_weather>\n\
                   <parameter=city>\nPrague\n</parameter>\n<parameter=days>\n2\n</parameter>\n\
                   </function>\n</tool_call>";
        let mut parser = StreamParser::new(true, Some(ToolDialect::Xml), tools);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in raw.chars() {
            let mut s = String::new();
            s.push(ch);
            for piece in parser.push(&s) {
                match piece {
                    StreamPiece::Reasoning(r) => reasoning.push_str(&r),
                    StreamPiece::Content(c) => content.push_str(&c),
                    StreamPiece::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for piece in parser.finish(FinishReason::EndOfSequence) {
            match piece {
                StreamPiece::Reasoning(r) => reasoning.push_str(&r),
                StreamPiece::Content(c) => content.push_str(&c),
                StreamPiece::ToolCall(tc) => calls.push(tc),
            }
        }
        assert_eq!(reasoning, "Need weather.");
        assert_eq!(content.trim(), "Checking now.");
        assert!(!content.contains("<tool_call>"));
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args, json!({"city": "Prague", "days": 2}));
        assert!(parser.saw_tool_call());
    }

    #[test]
    fn strips_stray_leading_think_close_when_thinking_is_off() {
        let raw = "</think>\nHello!";
        let parsed = parse_output(raw, FinishReason::EndOfSequence, false, Some(ToolDialect::Xml), &[]);
        assert_eq!(parsed.reasoning_content, None);
        assert_eq!(parsed.content.as_deref(), Some("Hello!"));

        let mut parser = StreamParser::new(false, Some(ToolDialect::Xml), Vec::new());
        let mut content = String::new();
        for ch in raw.chars() {
            for piece in parser.push(&ch.to_string()) {
                if let StreamPiece::Content(c) = piece {
                    content.push_str(&c);
                }
            }
        }
        for piece in parser.finish(FinishReason::EndOfSequence) {
            if let StreamPiece::Content(c) = piece {
                content.push_str(&c);
            }
        }
        assert_eq!(content, "Hello!");
    }
}
