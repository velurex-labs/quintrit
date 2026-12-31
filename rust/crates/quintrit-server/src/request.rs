//! Reads and checks the body of a generation request.
//!
//! A field with the value `null` counts as absent, and unknown fields are ignored. A field that would change the shape
//! of the answer and is not supported is refused, so that a client does not mistake a plain answer for the one it
//! asked for.

use crate::error::ApiError;
use crate::prompt::{chat_prompt, ChatOptions};
use crate::tools::{
    parse_reasoning_effort, parse_tool_choice, parse_tools, resolve_thinking, tool_dialect, ThinkingMode, ToolChoice,
    ToolDialect, ToolSpec,
};
use quintrit_runtime::{EmbeddingOptions, ModelArchitecture, PoolingType, SamplingConfig};
use serde_json::{Map, Value};

/// Largest number of stop sequences of a request.
pub const MAX_STOP_SEQUENCES: usize = 16;
/// Longest stop sequence of a request, in bytes.
pub const MAX_STOP_SEQUENCE_BYTES: usize = 256;
/// Largest accepted temperature.
const MAX_TEMPERATURE: f64 = 100.0;

/// A checked request, ready for the worker.
#[derive(Debug)]
pub(crate) struct GenerationRequest {
    pub(crate) prompt: String,
    /// The limit asked for; the worker caps it by the space left in the context window.
    pub(crate) max_tokens: usize,
    pub(crate) sampling: SamplingConfig,
    pub(crate) stops: Vec<String>,
    pub(crate) stream: bool,
    /// Whether a stream ends with a chunk that reports the token counts.
    pub(crate) include_usage: bool,
    /// Whether the chat prompt opened an unclosed `<think>\n` block.
    pub(crate) thinking_open: bool,
    /// Tool-call syntax expected from the model, if tool parsing is active.
    pub(crate) tool_dialect: Option<ToolDialect>,
    /// Declared tools for schema-aware XML parameter coercion.
    pub(crate) tools: Vec<ToolSpec>,
    /// Whether the assistant may emit more than one tool call in a single turn.
    pub(crate) parallel_tool_calls: bool,
}

/// What a request takes from the server.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Defaults {
    pub(crate) max_tokens: usize,
    /// Seed of a request that brings none.
    pub(crate) seed: u64,
    /// Default policy for `<think>...</think>` blocks when the request does not set one.
    pub(crate) thinking: ThinkingMode,
}

/// A request of `/v1/chat/completions`.
pub(crate) fn chat(body: &Value, arch: ModelArchitecture, defaults: Defaults) -> Result<GenerationRequest, ApiError> {
    let fields = object(body)?;
    let parameters = parameters(fields, defaults, true)?;
    let has_tools = present(fields, "tools").is_some_and(|v| !v.as_array().is_some_and(Vec::is_empty));
    if has_tools && tool_dialect(arch).is_none() {
        return Err(ApiError::unsupported("'tools': tool calling is not supported for this model architecture"));
    }
    let tools = parse_tools(fields.get("tools"))?;
    let tool_choice = parse_tool_choice(fields.get("tool_choice"), &tools)?;
    let parallel_tool_calls = match present(fields, "parallel_tool_calls") {
        None => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("'parallel_tool_calls' must be true or false")),
    };
    let effort = parse_reasoning_effort(fields.get("reasoning_effort"))?;
    let enable_thinking = parse_enable_thinking(fields)?;
    let tools_active = !tools.is_empty() && tool_choice != ToolChoice::None;
    let (thinking_open, reasoning_effort) = resolve_thinking(effort, enable_thinking, tools_active, defaults.thinking);
    let thinking_open = thinking_open && tool_dialect(arch).is_some();
    let options = ChatOptions {
        tools: &tools,
        tool_choice: &tool_choice,
        parallel_tool_calls,
        thinking_open,
        reasoning_effort,
    };
    let chat = chat_prompt(fields.get("messages"), arch, &options)?;
    let mut stops = chat.stops;
    stops.extend(parameters.stops);
    Ok(GenerationRequest {
        prompt: chat.prompt,
        max_tokens: parameters.max_tokens,
        sampling: parameters.sampling,
        stops,
        stream: parameters.stream,
        include_usage: parameters.include_usage,
        thinking_open: chat.thinking_open,
        tool_dialect: chat.tool_dialect,
        tools,
        parallel_tool_calls,
    })
}

/// A checked embedding request for `POST /v1/embeddings`.
#[derive(Debug)]
pub(crate) struct EmbeddingRequest {
    pub(crate) inputs: Vec<String>,
    pub(crate) options: EmbeddingOptions,
}

/// Parses and validates a `POST /v1/embeddings` request body.
pub(crate) fn embedding(body: &Value) -> Result<EmbeddingRequest, ApiError> {
    let fields = object(body)?;
    if let Some(fmt) = present(fields, "encoding_format") {
        match fmt.as_str() {
            Some("float") => {}
            Some(other) => {
                return Err(ApiError::unsupported(format!(
                    "'encoding_format' '{other}' is not supported; only 'float' is supported"
                )));
            }
            None => return Err(ApiError::invalid("'encoding_format' must be a string")),
        }
    }
    if present(fields, "dimensions").is_some() {
        return Err(ApiError::unsupported("'dimensions' is not supported; the model hidden size is returned"));
    }
    let inputs = match present(fields, "input") {
        Some(Value::String(text)) => vec![text.clone()],
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Err(ApiError::invalid("'input' must not be empty"));
            }
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::String(text) => out.push(text.clone()),
                    _ => {
                        return Err(ApiError::unsupported(
                            "'input' must be a string or an array of strings; token arrays are not supported",
                        ));
                    }
                }
            }
            out
        }
        _ => return Err(ApiError::invalid("'input' must be a string or an array of strings")),
    };
    let pooling = match present(fields, "pooling") {
        None => PoolingType::Last,
        Some(Value::String(name)) => PoolingType::parse(name).map_err(ApiError::invalid)?,
        Some(_) => return Err(ApiError::invalid("'pooling' must be a string ('last', 'mean', or 'cls')")),
    };
    let normalize = match present(fields, "normalize") {
        None => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(ApiError::invalid("'normalize' must be true or false")),
    };
    Ok(EmbeddingRequest { inputs, options: EmbeddingOptions { pooling, normalize } })
}

/// A request of `/v1/completions`: the prompt is continued as it is.
pub(crate) fn completion(body: &Value, defaults: Defaults) -> Result<GenerationRequest, ApiError> {
    let fields = object(body)?;
    let parameters = parameters(fields, defaults, false)?;
    let prompt = match present(fields, "prompt") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => match items.as_slice() {
            [Value::String(text)] => text.clone(),
            _ => {
                return Err(ApiError::unsupported(
                    "'prompt' must be a string or an array with exactly one string; token arrays and batches of \
                     prompts are not supported",
                ));
            }
        },
        _ => return Err(ApiError::invalid("'prompt' must be a string")),
    };
    Ok(GenerationRequest {
        prompt,
        max_tokens: parameters.max_tokens,
        sampling: parameters.sampling,
        stops: parameters.stops,
        stream: parameters.stream,
        include_usage: parameters.include_usage,
        thinking_open: false,
        tool_dialect: None,
        tools: Vec::new(),
        parallel_tool_calls: true,
    })
}

fn parse_enable_thinking(fields: &Map<String, Value>) -> Result<Option<bool>, ApiError> {
    let Some(kwargs) = present(fields, "chat_template_kwargs") else {
        return Ok(None);
    };
    let Some(obj) = kwargs.as_object() else {
        return Err(ApiError::invalid("'chat_template_kwargs' must be an object"));
    };
    match present(obj, "enable_thinking") {
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ApiError::invalid("'chat_template_kwargs.enable_thinking' must be true or false")),
    }
}

struct Parameters {
    max_tokens: usize,
    sampling: SamplingConfig,
    stops: Vec<String>,
    stream: bool,
    include_usage: bool,
}

fn parameters(fields: &Map<String, Value>, defaults: Defaults, allow_tools: bool) -> Result<Parameters, ApiError> {
    refuse_unsupported(fields, allow_tools)?;
    let standard = SamplingConfig::default();
    let temperature = number(fields, "temperature", 0.0, MAX_TEMPERATURE)?.map_or(standard.temperature, |v| v as f32);
    let top_p = number(fields, "top_p", 0.0, 1.0)?.map_or(standard.top_p, |v| v as f32);
    let top_k = count(fields, "top_k", 0)?.unwrap_or(standard.top_k);
    let seed = match present(fields, "seed") {
        None => defaults.seed,
        // Negative seeds are as good as any: their two's complement is taken.
        Some(v) => v
            .as_u64()
            .or_else(|| v.as_i64().map(|s| s as u64))
            .ok_or_else(|| ApiError::invalid("'seed' must be an integer"))?,
    };
    // `max_completion_tokens` is the newer name of `max_tokens` and wins where a client sends both.
    let max_tokens = count(fields, "max_tokens", 1)?;
    let max_tokens = count(fields, "max_completion_tokens", 1)?.or(max_tokens).unwrap_or(defaults.max_tokens);
    let stream = flag(fields, "stream")?;
    let include_usage = match present(fields, "stream_options") {
        None => false,
        Some(Value::Object(options)) => flag(options, "include_usage")?,
        Some(_) => return Err(ApiError::invalid("'stream_options' must be an object")),
    };
    Ok(Parameters {
        max_tokens,
        sampling: SamplingConfig { temperature, top_k, top_p, seed },
        stops: stop_sequences(fields)?,
        stream,
        include_usage,
    })
}

fn refuse_unsupported(fields: &Map<String, Value>, allow_tools: bool) -> Result<(), ApiError> {
    if present(fields, "n").is_some_and(|n| n.as_u64() != Some(1)) {
        return Err(ApiError::unsupported("only one choice per request is supported ('n' must be 1)"));
    }
    if !allow_tools {
        let empty = present(fields, "tools").is_none_or(|v| v.as_array().is_some_and(Vec::is_empty));
        if !empty {
            return Err(ApiError::unsupported("'tools' is only supported on /v1/chat/completions"));
        }
    }
    let functions_empty = present(fields, "functions").is_none_or(|v| v.as_array().is_some_and(Vec::is_empty));
    if !functions_empty {
        return Err(ApiError::unsupported("legacy 'functions' is not supported: use 'tools' instead"));
    }
    if present(fields, "function_call").is_some() {
        return Err(ApiError::unsupported("legacy 'function_call' is not supported: use 'tool_choice' instead"));
    }
    // `logprobs` is a flag in the chat API and a count in the completions API.
    let logprobs = present(fields, "logprobs").is_some_and(|v| v != &Value::Bool(false));
    let top_logprobs = present(fields, "top_logprobs").is_some_and(|v| v.as_u64() != Some(0));
    if logprobs || top_logprobs {
        return Err(ApiError::unsupported("log probabilities ('logprobs') are not supported"));
    }
    if present(fields, "response_format").is_some_and(|f| f.get("type").and_then(Value::as_str) != Some("text")) {
        return Err(ApiError::unsupported("only the text 'response_format' is supported"));
    }
    if flag(fields, "echo")? {
        return Err(ApiError::unsupported("'echo' is not supported"));
    }
    Ok(())
}

fn stop_sequences(fields: &Map<String, Value>) -> Result<Vec<String>, ApiError> {
    let wrong_type = || ApiError::invalid("'stop' must be a string or an array of strings");
    let stops = match present(fields, "stop") {
        None => Vec::new(),
        Some(Value::String(stop)) => vec![stop.clone()],
        Some(Value::Array(items)) => {
            if items.len() > MAX_STOP_SEQUENCES {
                return Err(ApiError::invalid(format!("at most {MAX_STOP_SEQUENCES} stop sequences are accepted")));
            }
            items.iter().map(|v| v.as_str().map(str::to_string).ok_or_else(wrong_type)).collect::<Result<_, _>>()?
        }
        Some(_) => return Err(wrong_type()),
    };
    if stops.iter().any(|s| s.len() > MAX_STOP_SEQUENCE_BYTES) {
        return Err(ApiError::invalid(format!(
            "a stop sequence may be at most {MAX_STOP_SEQUENCE_BYTES} bytes long"
        )));
    }
    Ok(stops)
}

fn object(body: &Value) -> Result<&Map<String, Value>, ApiError> {
    body.as_object().ok_or_else(|| ApiError::invalid("the request body must be a JSON object"))
}

fn present<'a>(fields: &'a Map<String, Value>, name: &str) -> Option<&'a Value> {
    fields.get(name).filter(|v| !v.is_null())
}

fn flag(fields: &Map<String, Value>, name: &str) -> Result<bool, ApiError> {
    match present(fields, name) {
        None => Ok(false),
        Some(v) => v.as_bool().ok_or_else(|| ApiError::invalid(format!("'{name}' must be true or false"))),
    }
}

/// A finite number in `min..=max`.
fn number(fields: &Map<String, Value>, name: &str, min: f64, max: f64) -> Result<Option<f64>, ApiError> {
    present(fields, name)
        .map(|v| {
            v.as_f64()
                .filter(|x| (min..=max).contains(x))
                .ok_or_else(|| ApiError::invalid(format!("'{name}' must be a number in {min}..={max}")))
        })
        .transpose()
}

/// An integer of at least `min`.
fn count(fields: &Map<String, Value>, name: &str, min: u64) -> Result<Option<usize>, ApiError> {
    present(fields, name)
        .map(|v| {
            v.as_u64()
                .filter(|&x| x >= min)
                .map(|x| usize::try_from(x).unwrap_or(usize::MAX))
                .ok_or_else(|| ApiError::invalid(format!("'{name}' must be an integer of at least {min}")))
        })
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const DEFAULTS: Defaults = Defaults { max_tokens: 99, seed: 1234, thinking: ThinkingMode::Auto };

    fn parse(extra: Value) -> Result<GenerationRequest, ApiError> {
        let mut body = json!({"prompt": "p"});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        completion(&body, DEFAULTS)
    }

    #[test]
    fn defaults_are_those_of_the_command_line_tool() {
        let request = parse(json!({})).unwrap();
        assert_eq!(request.max_tokens, 99);
        let s = request.sampling;
        assert_eq!((s.temperature, s.top_k, s.top_p, s.seed), (0.7, 40, 0.9, 1234));
        assert!(request.stops.is_empty() && !request.stream && !request.include_usage);
    }

    #[test]
    fn values_are_taken_and_null_counts_as_absent() {
        let request = parse(json!({
            "model": 5, "unknown": [1], "frequency_penalty": 1.5, "presence_penalty": "x",
            "temperature": 0, "top_p": 1, "top_k": 0, "seed": -1, "max_tokens": 3, "stop": "END",
            "stream": true, "stream_options": {"include_usage": true},
            "n": 1, "tools": [], "functions": null, "logprobs": false, "top_logprobs": 0,
            "response_format": {"type": "text"}, "echo": false
        }))
        .unwrap();
        let s = request.sampling;
        assert_eq!((s.temperature, s.top_k, s.top_p, s.seed), (0.0, 0, 1.0, u64::MAX));
        assert_eq!(request.max_tokens, 3);
        assert_eq!(request.stops, ["END"]);
        assert!(request.stream && request.include_usage);

        let request = parse(json!({"temperature": null, "max_tokens": null, "stop": null, "n": null})).unwrap();
        assert_eq!((request.max_tokens, request.sampling.temperature), (99, 0.7));
        assert_eq!(parse(json!({"max_tokens": 3, "max_completion_tokens": 7})).unwrap().max_tokens, 7);
        assert_eq!(parse(json!({"seed": u64::MAX})).unwrap().sampling.seed, u64::MAX);
    }

    #[test]
    fn out_of_range_and_wrong_types_are_refused() {
        let long = "x".repeat(MAX_STOP_SEQUENCE_BYTES + 1);
        for bad in [
            json!({"temperature": -0.1}),
            json!({"temperature": 101}),
            json!({"temperature": "1"}),
            json!({"top_p": 1.01}),
            json!({"top_p": -1}),
            json!({"top_k": -1}),
            json!({"top_k": 1.5}),
            json!({"max_tokens": 0}),
            json!({"max_tokens": -1}),
            json!({"max_completion_tokens": 0}),
            json!({"seed": 0.5}),
            json!({"stream": "yes"}),
            json!({"stream_options": true}),
            json!({"stop": 1}),
            json!({"stop": [1]}),
            json!({"stop": long}),
            json!({"stop": vec!["a"; MAX_STOP_SEQUENCES + 1]}),
        ] {
            assert_eq!(parse(bad.clone()).expect_err(&bad.to_string()).code, "invalid_value", "{bad}");
        }
        assert_eq!(parse(json!({"stop": vec!["a"; MAX_STOP_SEQUENCES]})).unwrap().stops.len(), MAX_STOP_SEQUENCES);
        assert!(parse(json!({"stop": "x".repeat(MAX_STOP_SEQUENCE_BYTES)})).is_ok());
    }

    #[test]
    fn unsupported_features_are_refused() {
        for bad in [
            json!({"n": 2}),
            json!({"n": 0}),
            json!({"tools": [{"type": "function"}]}),
            json!({"tools": {}}),
            json!({"functions": [{"name": "f"}]}),
            json!({"logprobs": true}),
            json!({"logprobs": 0}),
            json!({"top_logprobs": 3}),
            json!({"response_format": {"type": "json_object"}}),
            json!({"response_format": "json"}),
            json!({"echo": true}),
        ] {
            let error = parse(bad.clone()).expect_err(&bad.to_string());
            assert_eq!(error.code, "unsupported_parameter", "{bad}: {}", error.message);
        }
    }

    #[test]
    fn prompts_of_completions() {
        let prompt = |p: Value| completion(&json!({ "prompt": p }), DEFAULTS).map(|r| r.prompt);
        assert_eq!(prompt(json!("abc")).unwrap(), "abc");
        assert_eq!(prompt(json!(["abc"])).unwrap(), "abc");
        for bad in [json!(["a", "b"]), json!([]), json!([1, 2]), json!([[1, 2]]), json!(7), json!(null)] {
            assert!(prompt(bad.clone()).is_err(), "{bad}");
        }
        assert!(completion(&json!([]), DEFAULTS).is_err(), "the body must be an object");
    }

    #[test]
    fn a_chat_stops_at_its_own_sequences_and_at_those_of_the_request() {
        let body = json!({"messages": [{"role": "user", "content": "hi"}], "stop": ["END"]});
        let request = chat(&body, ModelArchitecture::BitNet, DEFAULTS).unwrap();
        assert_eq!(request.stops, ["<|eot_id|>", "<|end_of_text|>", "END"]);
        assert_eq!(request.prompt, "User: hi<|eot_id|>Assistant: ");
        // A request with tools hears about the tools first, whatever its messages hold.
        let body = json!({"messages": [{"role": "tool", "content": "x"}], "tools": [{}]});
        let error = chat(&body, ModelArchitecture::BitNet, DEFAULTS).unwrap_err();
        assert!(error.message.starts_with("'tools'"), "{}", error.message);
    }

    #[test]
    fn embedding_requests_parse_and_validate() {
        let single = embedding(&json!({"input": "hello"})).unwrap();
        assert_eq!(single.inputs, ["hello"]);
        assert_eq!(single.options.pooling, PoolingType::Last);
        assert!(single.options.normalize);

        let batch = embedding(&json!({
            "input": ["a", "b"],
            "pooling": "mean",
            "normalize": false,
            "encoding_format": "float",
            "model": "ignored",
        }))
        .unwrap();
        assert_eq!(batch.inputs, ["a", "b"]);
        assert_eq!(batch.options.pooling, PoolingType::Mean);
        assert!(!batch.options.normalize);

        for bad in [
            json!({}),
            json!({"input": []}),
            json!({"input": [1, 2, 3]}),
            json!({"input": "ok", "pooling": "max"}),
            json!({"input": "ok", "normalize": "yes"}),
            json!({"input": "ok", "encoding_format": "base64"}),
            json!({"input": "ok", "dimensions": 128}),
        ] {
            assert!(embedding(&bad).is_err(), "{bad}");
        }
    }
}
