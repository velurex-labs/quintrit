//! OpenAI Responses API (`POST /v1/responses`) adapter.
//!
//! Translates Responses API requests (`instructions`, `input` items, flat `tools`, `tool_choice`, `reasoning.effort`,
//! `max_output_tokens`) into the same [`GenerationRequest`] pipeline used by `/v1/chat/completions`, and formats
//! both non-streaming JSON responses and streaming SSE events (`response.created`, `response.output_item.added`,
//! `response.output_text.delta`, `response.function_call_arguments.delta`, `response.reasoning_summary_text.delta`,
//! `response.completed` / `response.incomplete`).
//!
//! This enables clients that require `wire_api = "responses"`, such as the OpenAI Codex CLI/extension and VS Code
//! Copilot Chat configured with `apiType: "responses"`.

use crate::error::ApiError;
use crate::prompt::{chat_prompt, ChatOptions};
use crate::queue::{Event, Ticket};
use crate::request::{Defaults, GenerationRequest};
use crate::tools::{
    parse_output, parse_reasoning_effort, parse_tool_choice, parse_tools, resolve_thinking, tool_dialect,
    ParsedToolCall, StreamParser, StreamPiece, ToolChoice, ToolDialect, ToolSpec,
};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use quintrit_runtime::{FinishReason, GenerationOutcome, ModelArchitecture, SamplingConfig};
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use tokio::sync::mpsc::UnboundedReceiver;

const MAX_TEMPERATURE: f64 = 100.0;

/// Parses and validates a `POST /v1/responses` request body into a [`GenerationRequest`].
pub(crate) fn parse_request(
    body: &Value,
    arch: ModelArchitecture,
    defaults: Defaults,
) -> Result<GenerationRequest, ApiError> {
    let fields = body.as_object().ok_or_else(|| ApiError::invalid("the request body must be a JSON object"))?;

    if fields.get("previous_response_id").is_some_and(|v| !v.is_null()) {
        return Err(ApiError::unsupported(
            "'previous_response_id' is not supported: send the full conversation history in 'input'",
        ));
    }

    let standard = SamplingConfig::default();
    let temperature = match fields.get("temperature").filter(|v| !v.is_null()) {
        None => standard.temperature,
        Some(v) => v
            .as_f64()
            .filter(|x| (0.0..=MAX_TEMPERATURE).contains(x))
            .ok_or_else(|| ApiError::invalid(format!("'temperature' must be a number in 0..={MAX_TEMPERATURE}")))?
            as f32,
    };
    let top_p = match fields.get("top_p").filter(|v| !v.is_null()) {
        None => standard.top_p,
        Some(v) => v
            .as_f64()
            .filter(|x| (0.0..=1.0).contains(x))
            .ok_or_else(|| ApiError::invalid("'top_p' must be a number in 0..=1"))? as f32,
    };
    let max_tokens = match fields.get("max_output_tokens").filter(|v| !v.is_null()) {
        None => defaults.max_tokens,
        Some(v) => v
            .as_u64()
            .filter(|&n| n >= 1)
            .map(|n| usize::try_from(n).unwrap_or(usize::MAX))
            .ok_or_else(|| ApiError::invalid("'max_output_tokens' must be an integer of at least 1"))?,
    };
    let stream = match fields.get("stream").filter(|v| !v.is_null()) {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("'stream' must be true or false")),
    };
    let parallel_tool_calls = match fields.get("parallel_tool_calls").filter(|v| !v.is_null()) {
        None => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("'parallel_tool_calls' must be true or false")),
    };

    // Normalize flat Responses API tool definitions (`{type, name, description, parameters}`) into the Chat format.
    let normalized_tools = normalize_tools(fields.get("tools"))?;
    let has_tools = !normalized_tools.is_empty();
    if has_tools && tool_dialect(arch).is_none() {
        return Err(ApiError::unsupported("'tools': tool calling is not supported for this model architecture"));
    }
    let tools_val = Value::Array(normalized_tools);
    let tools = parse_tools(if has_tools { Some(&tools_val) } else { None })?;

    let normalized_choice = normalize_tool_choice(fields.get("tool_choice"))?;
    let tool_choice = parse_tool_choice(normalized_choice.as_ref(), &tools)?;

    let effort_val = fields.get("reasoning").and_then(Value::as_object).and_then(|r| r.get("effort"));
    let effort = parse_reasoning_effort(effort_val)?;
    let tools_active = !tools.is_empty() && tool_choice != ToolChoice::None;
    let (thinking_open, reasoning_effort) = resolve_thinking(effort, None, tools_active, defaults.thinking);
    let thinking_open = thinking_open && tool_dialect(arch).is_some();

    let messages = build_messages(fields.get("instructions"), fields.get("input"))?;
    let messages_val = Value::Array(messages);
    let options = ChatOptions {
        tools: &tools,
        tool_choice: &tool_choice,
        parallel_tool_calls,
        thinking_open,
        reasoning_effort,
    };
    let chat = chat_prompt(Some(&messages_val), arch, &options)?;

    Ok(GenerationRequest {
        prompt: chat.prompt,
        max_tokens,
        sampling: SamplingConfig { temperature, top_k: standard.top_k, top_p, seed: defaults.seed },
        stops: chat.stops,
        stream,
        include_usage: true,
        thinking_open: chat.thinking_open,
        tool_dialect: chat.tool_dialect,
        tools,
        parallel_tool_calls,
    })
}

/// Converts Responses API tool definitions into Chat format.
///
/// - Flat `{type: "function", name, ...}` and nested `{type: "function", function: {...}}` are accepted.
/// - `{type: "namespace", name, tools: [...]}` groups (sent by Codex CLI) are flattened to `<namespace>.<tool>`.
/// - Built-in hosted tool types (e.g. `web_search`) are skipped rather than failing the request.
fn normalize_tools(value: Option<&Value>) -> Result<Vec<Value>, ApiError> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(Vec::new());
    };
    let Some(items) = value.as_array() else {
        return Err(ApiError::invalid("'tools' must be an array"));
    };
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(ApiError::invalid(format!("'tools[{i}]' must be an object")));
        };
        match obj.get("type").and_then(Value::as_str) {
            Some("function") => {
                if obj.contains_key("function") {
                    out.push(item.clone());
                } else {
                    out.push(flat_function_to_chat(obj, None));
                }
            }
            Some("namespace") => {
                let ns = obj.get("name").and_then(Value::as_str);
                if let Some(sub_tools) = obj.get("tools").and_then(Value::as_array) {
                    for sub in sub_tools {
                        if let Some(sub_obj) = sub.as_object()
                            && sub_obj.get("type").and_then(Value::as_str) == Some("function")
                        {
                            out.push(flat_function_to_chat(sub_obj, ns));
                        }
                    }
                }
            }
            Some(_) => {
                // Skip built-in server-side hosted tools (e.g. web_search) that a local model cannot execute.
            }
            None => return Err(ApiError::invalid(format!("'tools[{i}].type' must be a string"))),
        }
    }
    Ok(out)
}

fn flat_function_to_chat(obj: &Map<String, Value>, namespace: Option<&str>) -> Value {
    let mut func = Map::new();
    if let Some(name) = obj.get("name").and_then(Value::as_str) {
        let full_name = match namespace {
            Some(ns) if !ns.is_empty() => format!("{ns}.{name}"),
            _ => name.to_string(),
        };
        func.insert("name".to_string(), Value::String(full_name));
    }
    if let Some(desc) = obj.get("description") {
        func.insert("description".to_string(), desc.clone());
    }
    if let Some(params) = obj.get("parameters") {
        func.insert("parameters".to_string(), params.clone());
    }
    json!({"type": "function", "function": func})
}

/// Converts Responses API `tool_choice` (`{type: "function", name}` or nested) into Chat format.
fn normalize_tool_choice(value: Option<&Value>) -> Result<Option<Value>, ApiError> {
    let Some(value) = value.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if let Some(obj) = value.as_object()
        && obj.get("type").and_then(Value::as_str) == Some("function")
        && !obj.contains_key("function")
    {
        let Some(name) = obj.get("name").and_then(Value::as_str) else {
            return Err(ApiError::invalid("'tool_choice.name' must be a string"));
        };
        return Ok(Some(json!({"type": "function", "function": {"name": name}})));
    }
    Ok(Some(value.clone()))
}

/// Converts Responses API `instructions` + `input` into Chat Completions `messages`.
fn build_messages(instructions: Option<&Value>, input: Option<&Value>) -> Result<Vec<Value>, ApiError> {
    let mut messages = Vec::new();
    match instructions.filter(|v| !v.is_null()) {
        None => {}
        Some(Value::String(text)) => {
            if !text.is_empty() {
                messages.push(json!({"role": "system", "content": text}));
            }
        }
        Some(_) => return Err(ApiError::invalid("'instructions' must be a string")),
    }

    match input {
        Some(Value::String(text)) => {
            messages.push(json!({"role": "user", "content": text}));
        }
        Some(Value::Array(items)) => {
            let mut pending_reasoning: Option<String> = None;
            for (i, item) in items.iter().enumerate() {
                let Some(obj) = item.as_object() else {
                    return Err(ApiError::invalid(format!("'input[{i}]' must be an object")));
                };
                match obj.get("type").and_then(Value::as_str) {
                    Some("reasoning") => {
                        let text = extract_reasoning_item_text(obj);
                        if !text.is_empty() {
                            pending_reasoning = Some(match pending_reasoning {
                                Some(prev) => format!("{prev}\n{text}"),
                                None => text,
                            });
                        }
                    }
                    Some("function_call") => {
                        let call_id = obj.get("call_id").or_else(|| obj.get("id")).and_then(Value::as_str).unwrap_or("");
                        let name = obj
                            .get("name")
                            .and_then(Value::as_str)
                            .ok_or_else(|| ApiError::invalid(format!("'input[{i}].name' must be a string")))?;
                        let arguments = match obj.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v @ Value::Object(_)) => serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()),
                            None | Some(Value::Null) => "{}".to_string(),
                            Some(_) => {
                                return Err(ApiError::invalid(format!(
                                    "'input[{i}].arguments' must be a JSON string or object"
                                )));
                            }
                        };
                        let call = json!({
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments}
                        });
                        // Attach consecutive function calls (and any pending reasoning) to the same assistant message.
                        if let Some(last) = messages.last_mut()
                            && last.get("role").and_then(Value::as_str) == Some("assistant")
                            && last.get("tool_calls").is_some()
                        {
                            if let Some(tcs) = last.get_mut("tool_calls").and_then(Value::as_array_mut) {
                                tcs.push(call);
                            }
                        } else {
                            let mut msg = json!({
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [call]
                            });
                            if let Some(r) = pending_reasoning.take() {
                                msg.as_object_mut().unwrap().insert("reasoning_content".to_string(), Value::String(r));
                            }
                            messages.push(msg);
                        }
                    }
                    Some("function_call_output") => {
                        let call_id = obj.get("call_id").and_then(Value::as_str).unwrap_or("");
                        let content = match obj.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => serde_json::to_string(v).unwrap_or_default(),
                            None => String::new(),
                        };
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": content
                        }));
                    }
                    Some("message") | None => {
                        let role = obj
                            .get("role")
                            .and_then(Value::as_str)
                            .ok_or_else(|| ApiError::invalid(format!("'input[{i}].role' must be a string")))?;
                        let content = extract_input_content(i, obj.get("content"))?;
                        let mut msg = json!({"role": role, "content": content});
                        if role == "assistant"
                            && let Some(r) = pending_reasoning.take()
                        {
                            msg.as_object_mut().unwrap().insert("reasoning_content".to_string(), Value::String(r));
                        }
                        messages.push(msg);
                    }
                    Some(other) => {
                        return Err(ApiError::unsupported(format!("'input[{i}].type' '{other}' is not supported")));
                    }
                }
            }
        }
        _ => return Err(ApiError::invalid("'input' must be a string or an array of input items")),
    }

    if messages.is_empty() {
        return Err(ApiError::invalid("'input' must not be empty"));
    }
    Ok(messages)
}

fn extract_reasoning_item_text(obj: &Map<String, Value>) -> String {
    if let Some(summary) = obj.get("summary").and_then(Value::as_array) {
        let mut out = String::new();
        for part in summary {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(text);
            }
        }
        return out;
    }
    String::new()
}

fn extract_input_content(index: usize, value: Option<&Value>) -> Result<Value, ApiError> {
    match value {
        Some(Value::String(text)) => Ok(Value::String(text.clone())),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str);
                match (kind, part.get("text").and_then(Value::as_str)) {
                    (Some("input_text" | "output_text" | "text"), Some(piece)) => text.push_str(piece),
                    (Some("input_text" | "output_text" | "text"), None) => {
                        return Err(ApiError::invalid(format!(
                            "a text part of 'input[{index}].content' has no string 'text'"
                        )));
                    }
                    (Some(other), _) => {
                        return Err(ApiError::unsupported(format!(
                            "'input[{index}].content' has a part of type '{other}': only text parts are supported"
                        )));
                    }
                    (None, _) => {
                        return Err(ApiError::invalid(format!(
                            "a part of 'input[{index}].content' has no string 'type'"
                        )));
                    }
                }
            }
            Ok(Value::String(text))
        }
        _ => Err(ApiError::invalid(format!("'input[{index}].content' must be a string or an array of text parts"))),
    }
}

fn response_status(finish_reason: FinishReason) -> &'static str {
    match finish_reason {
        FinishReason::MaxTokens | FinishReason::ContextFull => "incomplete",
        _ => "completed",
    }
}

fn incomplete_details(finish_reason: FinishReason) -> Value {
    match finish_reason {
        FinishReason::MaxTokens | FinishReason::ContextFull => json!({"reason": "max_output_tokens"}),
        _ => Value::Null,
    }
}

fn usage_json(outcome: &GenerationOutcome) -> Value {
    let stats = outcome.stats;
    json!({
        "input_tokens": stats.prompt_tokens,
        "input_tokens_details": {"cached_tokens": stats.reused_prompt_tokens},
        "output_tokens": stats.generated_tokens,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": stats.prompt_tokens + stats.generated_tokens
    })
}

fn response_envelope(
    id: &str,
    created: u64,
    model: &str,
    status: &str,
    output: Value,
    usage: Value,
    incomplete: Value,
) -> Value {
    json!({
        "id": id,
        "object": "response",
        "created_at": created,
        "status": status,
        "model": model,
        "output": output,
        "usage": usage,
        "incomplete_details": incomplete,
        "error": Value::Null
    })
}

fn message_output_item(item_id: &str, text: &str, status: &str) -> Value {
    json!({
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [{
            "type": "output_text",
            "text": text,
            "annotations": []
        }]
    })
}

fn reasoning_output_item(item_id: &str, text: &str, status: &str) -> Value {
    json!({
        "id": item_id,
        "type": "reasoning",
        "status": status,
        "summary": [{
            "type": "summary_text",
            "text": text
        }]
    })
}

fn function_call_output_item(item_id: &str, call_id: &str, name: &str, arguments: &str, status: &str) -> Value {
    json!({
        "id": item_id,
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
        "status": status
    })
}

/// Builds the non-streaming `POST /v1/responses` JSON response.
#[allow(clippy::too_many_arguments)]
pub(crate) fn whole_response(
    id: String,
    created: u64,
    model: String,
    request_hash: u64,
    outcome: GenerationOutcome,
    thinking_open: bool,
    tool_dialect: Option<ToolDialect>,
    tools: &[ToolSpec],
    parallel_tool_calls: bool,
    call_id_fn: fn(u64, usize) -> String,
) -> Result<Response, ApiError> {
    if outcome.finish_reason == FinishReason::Cancelled {
        return Err(ApiError::internal("the generation was cancelled"));
    }
    let parsed = parse_output(&outcome.text, outcome.finish_reason, thinking_open, tool_dialect, tools);
    let mut output = Vec::new();
    let mut item_idx = 0usize;

    if let Some(reasoning) = parsed.reasoning_content {
        output.push(reasoning_output_item(&format!("rs_{request_hash:016x}_{item_idx}"), &reasoning, "completed"));
        item_idx += 1;
    }
    if let Some(content) = parsed.content {
        if !content.is_empty() || parsed.tool_calls.is_empty() {
            output.push(message_output_item(&format!("msg_{request_hash:016x}_{item_idx}"), &content, "completed"));
            item_idx += 1;
        }
    }
    let limit = if parallel_tool_calls { parsed.tool_calls.len() } else { 1.min(parsed.tool_calls.len()) };
    for (i, tc) in parsed.tool_calls.into_iter().take(limit).enumerate() {
        let call_id = call_id_fn(request_hash, i);
        output.push(function_call_output_item(
            &format!("fc_{request_hash:016x}_{item_idx}"),
            &call_id,
            &tc.name,
            &tc.arguments,
            "completed",
        ));
        item_idx += 1;
    }

    let status = response_status(outcome.finish_reason);
    let body = response_envelope(
        &id,
        created,
        &model,
        status,
        Value::Array(output),
        usage_json(&outcome),
        incomplete_details(outcome.finish_reason),
    );
    Ok(Json(body).into_response())
}

/// Builds the streaming SSE response for `POST /v1/responses`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_response(
    id: String,
    created: u64,
    model: String,
    request_hash: u64,
    parser: Option<StreamParser>,
    parallel_tool_calls: bool,
    ticket: Ticket,
    events: UnboundedReceiver<Event>,
    call_id_fn: fn(u64, usize) -> String,
) -> Response {
    let stream = ResponsesStream::new(id, created, model, request_hash, parser, parallel_tool_calls, ticket, events, call_id_fn);
    let sse = futures_util::stream::unfold(stream, ResponsesStream::next);
    Sse::new(sse).keep_alive(KeepAlive::default()).into_response()
}

struct ResponsesStream {
    id: String,
    created: u64,
    model: String,
    request_hash: u64,
    parser: Option<StreamParser>,
    parallel_tool_calls: bool,
    call_id_fn: fn(u64, usize) -> String,
    events: Option<UnboundedReceiver<Event>>,
    queued: VecDeque<SseEvent>,
    seq: u64,
    next_output_index: usize,
    next_tool_index: usize,
    completed_output: Vec<Value>,
    // Currently open items (at most one reasoning or one text message at a time).
    open_reasoning: Option<(usize, String, String)>, // (output_index, item_id, text)
    open_message: Option<(usize, String, String)>,   // (output_index, item_id, text)
    _ticket: Ticket,
}

impl ResponsesStream {
    #[allow(clippy::too_many_arguments)]
    fn new(
        id: String,
        created: u64,
        model: String,
        request_hash: u64,
        parser: Option<StreamParser>,
        parallel_tool_calls: bool,
        ticket: Ticket,
        events: UnboundedReceiver<Event>,
        call_id_fn: fn(u64, usize) -> String,
    ) -> Self {
        let mut s = Self {
            id,
            created,
            model,
            request_hash,
            parser,
            parallel_tool_calls,
            call_id_fn,
            events: Some(events),
            queued: VecDeque::new(),
            seq: 0,
            next_output_index: 0,
            next_tool_index: 0,
            completed_output: Vec::new(),
            open_reasoning: None,
            open_message: None,
            _ticket: ticket,
        };
        let initial = response_envelope(&s.id, s.created, &s.model, "in_progress", json!([]), Value::Null, Value::Null);
        s.emit("response.created", json!({"type": "response.created", "response": initial}));
        let in_prog = response_envelope(&s.id, s.created, &s.model, "in_progress", json!([]), Value::Null, Value::Null);
        s.emit("response.in_progress", json!({"type": "response.in_progress", "response": in_prog}));
        s
    }

    fn emit(&mut self, event_name: &'static str, mut payload: Value) {
        let seq = self.seq;
        self.seq += 1;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("sequence_number".to_string(), json!(seq));
        }
        let data = serde_json::to_string(&payload).expect("response event serializes to JSON");
        self.queued.push_back(SseEvent::default().event(event_name).data(data));
    }

    fn close_reasoning(&mut self) {
        let Some((output_index, item_id, text)) = self.open_reasoning.take() else {
            return;
        };
        self.emit(
            "response.reasoning_summary_text.done",
            json!({
                "type": "response.reasoning_summary_text.done",
                "item_id": item_id,
                "output_index": output_index,
                "summary_index": 0,
                "text": text
            }),
        );
        let item = reasoning_output_item(&item_id, &text, "completed");
        self.emit(
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": item
            }),
        );
        self.completed_output.push(item);
    }

    fn close_message(&mut self) {
        let Some((output_index, item_id, text)) = self.open_message.take() else {
            return;
        };
        self.emit(
            "response.output_text.done",
            json!({
                "type": "response.output_text.done",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "text": text
            }),
        );
        let part = json!({"type": "output_text", "text": text, "annotations": []});
        self.emit(
            "response.content_part.done",
            json!({
                "type": "response.content_part.done",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": part
            }),
        );
        let item = message_output_item(&item_id, &text, "completed");
        self.emit(
            "response.output_item.done",
            json!({
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": item
            }),
        );
        self.completed_output.push(item);
    }

    fn push_reasoning(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if self.open_reasoning.is_none() {
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("rs_{:016x}_{output_index}", self.request_hash);
            let item = reasoning_output_item(&item_id, "", "in_progress");
            self.emit(
                "response.output_item.added",
                json!({"type": "response.output_item.added", "output_index": output_index, "item": item}),
            );
            self.emit(
                "response.reasoning_summary_part.added",
                json!({
                    "type": "response.reasoning_summary_part.added",
                    "item_id": item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""}
                }),
            );
            self.open_reasoning = Some((output_index, item_id, String::new()));
        }
        let (output_index, item_id, text) = self.open_reasoning.as_mut().unwrap();
        text.push_str(delta);
        let output_index = *output_index;
        let item_id = item_id.clone();
        self.emit(
            "response.reasoning_summary_text.delta",
            json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": item_id,
                "output_index": output_index,
                "summary_index": 0,
                "delta": delta
            }),
        );
    }

    fn push_content(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        self.close_reasoning();
        if self.open_message.is_none() {
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = format!("msg_{:016x}_{output_index}", self.request_hash);
            let item = json!({
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": []
            });
            self.emit(
                "response.output_item.added",
                json!({"type": "response.output_item.added", "output_index": output_index, "item": item}),
            );
            self.emit(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []}
                }),
            );
            self.open_message = Some((output_index, item_id, String::new()));
        }
        let (output_index, item_id, text) = self.open_message.as_mut().unwrap();
        text.push_str(delta);
        let output_index = *output_index;
        let item_id = item_id.clone();
        self.emit(
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": delta
            }),
        );
    }

    fn push_tool_call(&mut self, tc: ParsedToolCall) {
        if !self.parallel_tool_calls && self.next_tool_index >= 1 {
            return;
        }
        self.close_reasoning();
        self.close_message();
        let output_index = self.next_output_index;
        self.next_output_index += 1;
        let call_index = self.next_tool_index;
        self.next_tool_index += 1;
        let item_id = format!("fc_{:016x}_{output_index}", self.request_hash);
        let call_id = (self.call_id_fn)(self.request_hash, call_index);
        let initial_item = function_call_output_item(&item_id, &call_id, &tc.name, "", "in_progress");
        self.emit(
            "response.output_item.added",
            json!({"type": "response.output_item.added", "output_index": output_index, "item": initial_item}),
        );
        self.emit(
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": item_id,
                "output_index": output_index,
                "delta": tc.arguments
            }),
        );
        self.emit(
            "response.function_call_arguments.done",
            json!({
                "type": "response.function_call_arguments.done",
                "item_id": item_id,
                "output_index": output_index,
                "arguments": tc.arguments
            }),
        );
        let done_item = function_call_output_item(&item_id, &call_id, &tc.name, &tc.arguments, "completed");
        self.emit(
            "response.output_item.done",
            json!({"type": "response.output_item.done", "output_index": output_index, "item": done_item}),
        );
        self.completed_output.push(done_item);
    }

    fn push_piece(&mut self, piece: StreamPiece) {
        match piece {
            StreamPiece::Reasoning(r) => self.push_reasoning(&r),
            StreamPiece::Content(c) => self.push_content(&c),
            StreamPiece::ToolCall(tc) => self.push_tool_call(tc),
        }
    }

    fn take(&mut self, event: Option<Event>) {
        let failure = match event {
            Some(Event::Started) => return,
            Some(Event::Text(text)) => {
                if let Some(parser) = &mut self.parser {
                    let pieces = parser.push(&text);
                    for piece in pieces {
                        self.push_piece(piece);
                    }
                } else {
                    self.push_content(&text);
                }
                return;
            }
            Some(Event::Finished(outcome)) => {
                if outcome.finish_reason == FinishReason::Cancelled {
                    ApiError::internal("the generation was cancelled")
                } else {
                    if let Some(parser) = &mut self.parser {
                        let pieces = parser.finish(outcome.finish_reason);
                        for piece in pieces {
                            self.push_piece(piece);
                        }
                    }
                    self.close_reasoning();
                    self.close_message();
                    let status = response_status(outcome.finish_reason);
                    let final_event = if status == "incomplete" { "response.incomplete" } else { "response.completed" };
                    let resp = response_envelope(
                        &self.id,
                        self.created,
                        &self.model,
                        status,
                        Value::Array(std::mem::take(&mut self.completed_output)),
                        usage_json(&outcome),
                        incomplete_details(outcome.finish_reason),
                    );
                    self.emit(final_event, json!({"type": final_event, "response": resp}));
                    self.events = None;
                    return;
                }
            }
            Some(Event::Failed(error)) => error,
            Some(Event::Embedded(_)) => ApiError::internal("unexpected embedding event on responses stream"),
            None => ApiError::internal("the inference worker has stopped"),
        };
        let err_json = serde_json::to_value(failure.body()).unwrap_or(Value::Null);
        let err_detail = err_json.get("error").cloned().unwrap_or(err_json);
        let failed = response_envelope(&self.id, self.created, &self.model, "failed", json!([]), Value::Null, Value::Null);
        let mut resp = failed;
        resp.as_object_mut().unwrap().insert("error".to_string(), err_detail);
        self.emit("response.failed", json!({"type": "response.failed", "response": resp}));
        self.events = None;
    }

    async fn next(mut self) -> Option<(Result<SseEvent, Infallible>, Self)> {
        loop {
            if let Some(event) = self.queued.pop_front() {
                return Some((Ok(event), self));
            }
            let event = self.events.as_mut()?.recv().await;
            self.take(event);
        }
    }
}
