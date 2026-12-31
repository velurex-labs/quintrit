//! End-to-end HTTP tests for tool calling and reasoning (`<think>...</think>`) using scripted backends.

mod common;

use common::{Command, Script};
use quintrit_runtime::{FinishReason, ModelArchitecture};
use quintrit_server::{ServerConfig, ThinkingMode};
use serde_json::{json, Value};

fn weather_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather forecast for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "metric": {"type": "boolean"}
                },
                "required": ["city"]
            }
        }
    })
}

fn config() -> ServerConfig {
    ServerConfig { model_id: "test-tools".to_string(), ..ServerConfig::default() }
}

#[test]
fn non_streaming_and_streaming_xml_tool_call_match() {
    let raw = "Plan call.</think>\n\n<tool_call>\n<function=get_weather>\n\
               <parameter=city>\nPrague\n</parameter>\n\
               <parameter=days>\n3\n</parameter>\n\
               <parameter=metric>\ntrue\n</parameter>\n\
               </function>\n</tool_call>";

    // Non-streaming request.
    let (server, script) = Script::server_with_arch(config(), ModelArchitecture::Qwen35);
    let body = json!({
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": [weather_tool()],
        "stream": false
    });
    let conn = server.start_post("/v1/chat/completions", &body);
    let prompt = script.began();
    assert!(prompt.contains("<tools>"), "{prompt}");
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n"), "{prompt}");
    script.send(Command::Text(raw));
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let json = conn.response().ok();
    let choice = &json["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls", "{json}");
    assert!(choice["message"]["content"].is_null(), "{json}");
    assert_eq!(choice["message"]["reasoning_content"], "Plan call.", "{json}");
    let tc = &choice["message"]["tool_calls"][0];
    assert!(tc["id"].as_str().unwrap().starts_with("call_"), "{tc}");
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "Prague", "days": 3, "metric": true}));

    // Streaming request, chunked byte by byte.
    let mut stream_body = body;
    stream_body["stream"] = json!(true);
    let conn = server.start_post("/v1/chat/completions", &stream_body);
    let _ = script.began();
    for i in 0..raw.len() {
        script.send(Command::Text(&raw[i..i + 1]));
    }
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let chunks = conn.response().chunks();

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tc_name = String::new();
    let mut tc_args = String::new();
    let mut tc_id = String::new();
    let mut finish_reason = Value::Null;
    for chunk in &chunks {
        let ch = &chunk["choices"][0];
        let delta = &ch["delta"];
        if let Some(r) = delta["reasoning_content"].as_str() {
            reasoning.push_str(r);
        }
        if let Some(c) = delta["content"].as_str() {
            content.push_str(c);
        }
        if let Some(tcs) = delta["tool_calls"].as_array() {
            let t = &tcs[0];
            if let Some(id) = t["id"].as_str() {
                tc_id = id.to_string();
            }
            if let Some(name) = t["function"]["name"].as_str() {
                tc_name.push_str(name);
            }
            if let Some(a) = t["function"]["arguments"].as_str() {
                tc_args.push_str(a);
            }
        }
        if !ch["finish_reason"].is_null() {
            finish_reason = ch["finish_reason"].clone();
        }
    }
    assert_eq!(reasoning, "Plan call.");
    assert!(!content.contains("<tool_call>") && !content.contains("</think>"), "leaked tag: {content:?}");
    assert!(tc_id.starts_with("call_"));
    assert_eq!(tc_name, "get_weather");
    let streamed_args: Value = serde_json::from_str(&tc_args).unwrap();
    assert_eq!(streamed_args, args);
    assert_eq!(finish_reason, "tool_calls");
}

#[test]
fn plain_text_reply_with_tools_and_thinking_disabled() {
    let (server, script) = Script::server_with_arch(config(), ModelArchitecture::Qwen35);
    let body = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [weather_tool()],
        "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let conn = server.start_post("/v1/chat/completions", &body);
    let prompt = script.began();
    assert!(prompt.contains("<tools>"));
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    script.send(Command::Text("Hello there!"));
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let json = conn.response().ok();
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["choices"][0]["message"]["content"], "Hello there!");
    assert!(json["choices"][0]["message"].get("tool_calls").is_none());
}

#[test]
fn tool_choice_none_omits_tools_from_prompt() {
    let (server, script) = Script::server_with_arch(config(), ModelArchitecture::Qwen35);
    let body = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [weather_tool()],
        "tool_choice": "none"
    });
    let conn = server.start_post("/v1/chat/completions", &body);
    let prompt = script.began();
    assert!(!prompt.contains("<tools>"), "{prompt}");
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    script.send(Command::Text("Plain reply."));
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let json = conn.response().ok();
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["choices"][0]["message"]["content"], "Plain reply.");
}

#[test]
fn models_endpoint_lists_reasoning_efforts_for_reasoning_architectures() {
    let (server, _script) = Script::server_with_arch(config(), ModelArchitecture::Qwen35);
    let list = server.get("/v1/models?detailed=true").ok();
    let efforts = list["data"][0]["reasoning_efforts"].as_array().expect("reasoning_efforts must be present");
    assert!(efforts.iter().any(|v| v == "none"));
    assert!(efforts.iter().any(|v| v == "minimal"));
    assert!(efforts.iter().any(|v| v == "high"));
    assert!(efforts.iter().any(|v| v == "max"));

    let single = server.get("/v1/models/test-tools").ok();
    assert_eq!(single["id"], "test-tools");
    assert!(single["reasoning_efforts"].is_array());
}

#[test]
fn accepts_dotted_tool_names_more_than_64_tools_and_effort_aliases() {
    let (server, script) = Script::server_with_arch_and_context(config(), ModelArchitecture::Qwen35, 32_768);
    let mut tools: Vec<Value> = (0..80)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("mcp.tool_{i}"),
                    "description": "Synthetic tool",
                    "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}
                }
            })
        })
        .collect();
    tools.push(weather_tool());

    let body = json!({
        "messages": [
            {"role": "user", "content": "Think first."},
            {"role": "assistant", "content": null, "reasoning_content": "Brief thought."},
            {"role": "user", "content": "Now call tool."}
        ],
        "tools": tools,
        "reasoning_effort": "minimal",
        "parallel_tool_calls": false
    });
    let conn = server.start_post("/v1/chat/completions", &body);
    let prompt = script.began();
    assert!(prompt.contains("Reasoning effort is set to low."), "{prompt}");
    assert!(prompt.contains("Call at most ONE function in your next reply."), "{prompt}");
    assert!(prompt.contains("mcp.tool_79"), "{prompt}");
    let raw = "OK</think>\n\n\
               <tool_call><function=mcp.tool_0><parameter=x>\n1\n</parameter></function></tool_call>\n\
               <tool_call><function=mcp.tool_1><parameter=x>\n2\n</parameter></function></tool_call>";
    script.send(Command::Text(raw));
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let json = conn.response().ok();
    let calls = json["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1, "parallel_tool_calls=false must cap emitted calls to one: {calls:?}");
    assert_eq!(calls[0]["function"]["name"], "mcp.tool_0");
}

#[test]
fn default_thinking_mode_on_opens_think_without_tools() {
    let cfg = ServerConfig { default_thinking: ThinkingMode::On, ..config() };
    let (server, script) = Script::server_with_arch(cfg, ModelArchitecture::Qwen35);
    let body = json!({"messages": [{"role": "user", "content": "Hello"}]});
    let conn = server.start_post("/v1/chat/completions", &body);
    let prompt = script.began();
    assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n"), "{prompt}");
    script.send(Command::Text("Reasoning.</think>\n\nHi!"));
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let json = conn.response().ok();
    assert_eq!(json["choices"][0]["message"]["reasoning_content"], "Reasoning.");
    assert_eq!(json["choices"][0]["message"]["content"], "Hi!");
}
