//! End-to-end HTTP tests for the OpenAI Responses API (`POST /v1/responses`), used by Codex and VS Code Copilot.

mod common;

use common::{Command, Script};
use quintrit_runtime::{FinishReason, ModelArchitecture};
use quintrit_server::ServerConfig;
use serde_json::{json, Value};

fn config() -> ServerConfig {
    ServerConfig { model_id: "test-responses".to_string(), ..ServerConfig::default() }
}

fn flat_weather_tool() -> Value {
    json!({
        "type": "function",
        "name": "get_weather",
        "description": "Get weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"}
            },
            "required": ["city"]
        }
    })
}

fn parse_sse_events(raw: &str) -> Vec<(String, Value)> {
    let mut events = Vec::new();
    let mut event_name = String::new();
    for block in raw.split("\n\n") {
        let mut data_lines = Vec::new();
        event_name.clear();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                event_name = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim());
            }
        }
        if !data_lines.is_empty() {
            let payload: Value = serde_json::from_str(&data_lines.join("\n")).expect("SSE data must be valid JSON");
            events.push((event_name.clone(), payload));
        }
    }
    events
}

#[test]
fn non_streaming_responses_with_reasoning_and_function_call() {
    let (server, script) = Script::server_with_arch(config(), ModelArchitecture::Qwen35);
    let body = json!({
        "model": "test-responses",
        "instructions": "Be brief.",
        "input": "Weather in Prague for 2 days?",
        "tools": [flat_weather_tool()],
        "tool_choice": {"type": "function", "name": "get_weather"},
        "reasoning": {"effort": "low"},
        "max_output_tokens": 128,
        "stream": false
    });
    let conn = server.start_post("/v1/responses", &body);
    let prompt = script.began();
    assert!(prompt.contains("Be brief."), "{prompt}");
    assert!(prompt.contains("Reasoning effort is set to low."), "{prompt}");
    assert!(prompt.contains("MUST call the function 'get_weather'"), "{prompt}");
    let raw = "Need weather.</think>\n\n\
               <tool_call>\n<function=get_weather>\n\
               <parameter=city>\nPrague\n</parameter>\n\
               <parameter=days>\n2\n</parameter>\n\
               </function>\n</tool_call>";
    script.send(Command::Text(raw));
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let json = conn.response().ok();
    assert_eq!(json["object"], "response");
    assert_eq!(json["status"], "completed");
    assert_eq!(json["model"], "test-responses");
    assert!(json["id"].as_str().unwrap().starts_with("resp_"));

    let output = json["output"].as_array().unwrap();
    assert_eq!(output.len(), 2, "{json}");
    assert_eq!(output[0]["type"], "reasoning");
    assert_eq!(output[0]["summary"][0]["text"], "Need weather.");
    assert_eq!(output[1]["type"], "function_call");
    assert_eq!(output[1]["name"], "get_weather");
    let args: Value = serde_json::from_str(output[1]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "Prague", "days": 2}));
    assert!(json["usage"]["input_tokens"].is_u64());
    assert!(json["usage"]["output_tokens"].is_u64());
    assert!(json["usage"]["total_tokens"].is_u64());
}

#[test]
fn streaming_responses_emits_lifecycle_and_function_call_events() {
    let (server, script) = Script::server_with_arch(config(), ModelArchitecture::Qwen35);
    let body = json!({
        "model": "test-responses",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Prior thought."}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Brno\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "18C cloudy"}
        ],
        "tools": [flat_weather_tool()],
        "stream": true
    });
    let conn = server.start_post("/v1/responses", &body);
    let prompt = script.began();
    assert!(prompt.contains("18C cloudy"), "{prompt}");
    assert!(prompt.contains("Prior thought."), "{prompt}");
    script.send(Command::Text("Done.</think>\n\nIt is 18C and cloudy in Brno."));
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let response = conn.response();
    assert_eq!(response.status, 200);
    let events = parse_sse_events(&response.body);

    // Sequence numbers must be strictly increasing from 0.
    for (expected, (_, payload)) in events.iter().enumerate() {
        assert_eq!(payload["sequence_number"].as_u64(), Some(expected as u64), "{events:?}");
    }
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names[0], "response.created");
    assert_eq!(names[1], "response.in_progress");
    assert!(names.contains(&"response.reasoning_summary_text.delta"), "{names:?}");
    assert!(names.contains(&"response.output_text.delta"), "{names:?}");
    assert_eq!(*names.last().unwrap(), "response.completed", "{names:?}");

    let final_resp = &events.last().unwrap().1["response"];
    assert_eq!(final_resp["status"], "completed");
    let output = final_resp["output"].as_array().unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(output[0]["type"], "reasoning");
    assert_eq!(output[0]["summary"][0]["text"], "Done.");
    assert_eq!(output[1]["type"], "message");
    assert_eq!(output[1]["content"][0]["text"], "It is 18C and cloudy in Brno.");
}

#[test]
fn responses_reports_incomplete_on_max_tokens_and_refuses_previous_response_id() {
    let (server, script) = Script::server_with_arch(config(), ModelArchitecture::BitNet);
    let bad = server.post("/v1/responses", &json!({"input": "hi", "previous_response_id": "resp_123"}));
    assert_eq!(bad.error(400), "unsupported_parameter");

    let conn = server.start_post("/v1/responses", &json!({"input": "hi", "max_output_tokens": 2}));
    let _ = script.began();
    script.send(Command::Text("part"));
    script.send(Command::Finish(FinishReason::MaxTokens));
    let json = conn.response().ok();
    assert_eq!(json["status"], "incomplete");
    assert_eq!(json["incomplete_details"]["reason"], "max_output_tokens");
}

#[test]
fn responses_accepts_codex_namespace_and_hosted_tools() {
    let (server, script) = Script::server_with_arch_and_context(config(), ModelArchitecture::Qwen35, 8192);
    let body = json!({
        "model": "test-responses",
        "input": [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Be concise."}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Ask user."}]}
        ],
        "tools": [
            {
                "type": "function",
                "name": "exec_command",
                "description": "Run a shell command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
            },
            {
                "type": "namespace",
                "name": "message_user",
                "description": "Ask the user questions.",
                "tools": [{
                    "type": "function",
                    "name": "request_user_input",
                    "description": "Ask a short question.",
                    "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}}
                }]
            },
            {"type": "web_search", "external_web_access": false}
        ],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
        "reasoning": {"effort": "medium", "summary": "auto"},
        "include": ["reasoning.encrypted_content"],
        "text": null,
        "store": false,
        "stream": false
    });
    let conn = server.start_post("/v1/responses", &body);
    let prompt = script.began();
    assert!(prompt.contains("exec_command"), "{prompt}");
    assert!(prompt.contains("message_user.request_user_input"), "{prompt}");
    assert!(!prompt.contains("web_search"), "{prompt}");
    script.send(Command::Text("Done.</think>\n\nReady."));
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let json = conn.response().ok();
    assert_eq!(json["status"], "completed");
}
