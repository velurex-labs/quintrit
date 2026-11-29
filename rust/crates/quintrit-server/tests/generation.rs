//! Answers of a real engine on a synthetic model: greedy output equal to the direct engine call, finish reasons, token
//! counts, seeds, the stream format and the KV cache across requests, also after a client has hung up.

mod common;

use common::*;
use quintrit_runtime::{
    default_chat_stop_sequences, format_chat_prompt, ChatMessage, FinishReason, GenerationOutcome, InferenceEngine,
    ModelArchitecture, SamplingConfig,
};
use quintrit_server::ServerConfig;
use serde_json::{json, Value};

const CONTEXT: usize = 160;

fn config() -> ServerConfig {
    ServerConfig { model_id: "synthetic-model".to_string(), ..ServerConfig::default() }
}

/// What the engine itself produces with an empty cache.
fn direct(
    engine: &mut InferenceEngine,
    prompt: &str,
    max_tokens: usize,
    sampling: &SamplingConfig,
    stops: &[&str],
) -> GenerationOutcome {
    engine.kv_cache.reset();
    engine.generate_cancellable(prompt, max_tokens, sampling, stops, |_| true).unwrap()
}

fn chat_text(engine: &mut InferenceEngine, messages: &[(&str, &str)], max_tokens: usize) -> GenerationOutcome {
    let messages: Vec<ChatMessage> = messages
        .iter()
        .map(|(role, content)| ChatMessage { role: role.to_string(), content: content.to_string(), name: None })
        .collect();
    let prompt = format_chat_prompt(&messages, ModelArchitecture::Llama);
    let stops = default_chat_stop_sequences(ModelArchitecture::Llama);
    direct(engine, &prompt, max_tokens, &SamplingConfig::greedy(), stops)
}

fn usage(outcome: &GenerationOutcome) -> (u64, u64, u64) {
    let (p, c) = (outcome.stats.prompt_tokens as u64, outcome.stats.generated_tokens as u64);
    (p, c, p + c)
}

fn reported(usage: &Value) -> (u64, u64, u64) {
    let field = |name: &str| usage[name].as_u64().unwrap();
    (field("prompt_tokens"), field("completion_tokens"), field("total_tokens"))
}

fn api_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::EndOfSequence | FinishReason::StopSequence => "stop",
        FinishReason::MaxTokens | FinishReason::ContextFull => "length",
        FinishReason::Cancelled => unreachable!("nothing cancels these"),
    }
}

#[test]
fn greedy_answers_equal_those_of_the_engine() {
    let model = Model::new(CONTEXT);
    let server = model.server(config());
    let mut engine = model.engine();
    let messages = [("system", "Be brief."), ("user", "Hello"), ("assistant", "Hi."), ("user", "And now?")];
    let want = chat_text(&mut engine, &messages, 20);
    let body = json!({
        "model": "whatever",
        "messages": messages.map(|(role, content)| json!({"role": role, "content": content})),
        "temperature": 0,
        "max_tokens": 20
    });

    let answer = server.post("/v1/chat/completions", &body).ok();
    assert_eq!(answer["object"], "chat.completion");
    assert_eq!(answer["model"], "synthetic-model");
    assert!(answer["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert!(answer["created"].as_u64().unwrap() > 1_700_000_000);
    let choice = &answer["choices"][0];
    assert_eq!(answer["choices"].as_array().unwrap().len(), 1);
    assert_eq!((choice["index"].as_u64(), choice["message"]["role"].as_str()), (Some(0), Some("assistant")));
    assert_eq!(choice["message"]["content"], want.text);
    assert_eq!(choice["finish_reason"], api_reason(want.finish_reason));
    assert!(choice["logprobs"].is_null() && choice["message"].get("tool_calls").is_none());
    assert_eq!(reported(&answer["usage"]), usage(&want));

    let want = direct(&mut engine, "Once upon", 24, &SamplingConfig::greedy(), &[]);
    let body = json!({"prompt": ["Once upon"], "temperature": 0, "max_completion_tokens": 24});
    let answer = server.post("/v1/completions", &body).ok();
    assert_eq!(answer["object"], "text_completion");
    assert!(answer["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(answer["choices"][0]["text"], want.text);
    assert_eq!(answer["choices"][0]["finish_reason"], api_reason(want.finish_reason));
    assert_eq!(reported(&answer["usage"]), usage(&want));
}

#[test]
fn a_chat_stream_has_the_chunks_of_the_api() {
    let model = Model::new(CONTEXT);
    let server = model.server(config());
    let want = chat_text(&mut model.engine(), &[("user", "stream, please")], 16);
    for include_usage in [false, true] {
        let body = json!({
            "messages": [{"role": "user", "content": "stream, please"}],
            "temperature": 0, "max_tokens": 16, "stream": true,
            "stream_options": {"include_usage": include_usage}
        });
        let mut chunks = server.post("/v1/chat/completions", &body).chunks();
        let id = chunks[0]["id"].clone();
        for chunk in &chunks {
            assert_eq!(chunk["object"], "chat.completion.chunk");
            assert_eq!((&chunk["id"], &chunk["model"]), (&id, &json!("synthetic-model")));
        }
        if include_usage {
            let last = chunks.pop().unwrap();
            assert_eq!(last["choices"], json!([]));
            assert_eq!(reported(&last["usage"]), usage(&want));
            assert!(chunks.iter().all(|c| c.get("usage") == Some(&Value::Null)));
        } else {
            assert!(chunks.iter().all(|c| c.get("usage").is_none()));
        }
        assert_eq!(chunks[0]["choices"][0]["delta"], json!({"role": "assistant", "content": ""}));
        let last = chunks.pop().unwrap();
        assert_eq!(last["choices"][0]["delta"], json!({}));
        assert_eq!(last["choices"][0]["finish_reason"], api_reason(want.finish_reason));
        let mut text = String::new();
        for chunk in &chunks[1..] {
            let choice = &chunk["choices"][0];
            assert!(choice["finish_reason"].is_null() && choice["delta"].get("role").is_none());
            text.push_str(choice["delta"]["content"].as_str().unwrap());
        }
        assert_eq!(text, want.text);
    }
}

#[test]
fn a_completion_stream_has_the_chunks_of_the_api() {
    let model = Model::new(CONTEXT);
    let server = model.server(config());
    let want = direct(&mut model.engine(), "stream", 16, &SamplingConfig::greedy(), &[]);
    let body = json!({
        "prompt": "stream", "temperature": 0, "max_tokens": 16, "stream": true,
        "stream_options": {"include_usage": true}
    });
    let mut chunks = server.post("/v1/completions", &body).chunks();
    assert_eq!(reported(&chunks.pop().unwrap()["usage"]), usage(&want));
    let last = chunks.pop().unwrap();
    assert_eq!(last["choices"][0]["text"], "");
    assert_eq!(last["choices"][0]["finish_reason"], api_reason(want.finish_reason));
    let text: String = chunks.iter().map(|c| c["choices"][0]["text"].as_str().unwrap()).collect();
    assert_eq!(text, want.text);
    assert!(chunks.iter().all(|c| c["object"] == "text_completion" && c["choices"][0]["finish_reason"].is_null()));
}

#[test]
fn finish_reasons_and_limits() {
    let model = Model::new(CONTEXT);
    let server = model.server(ServerConfig { default_max_tokens: 5, ..config() });
    let mut engine = model.engine();
    let greedy = SamplingConfig::greedy();
    let post = |body: Value| server.post("/v1/completions", &body).ok();
    let (prompt, long) = (0..100)
        .map(|i| format!("p{i}"))
        .find_map(|p| {
            let outcome = direct(&mut engine, &p, 12, &greedy, &[]);
            (outcome.finish_reason == FinishReason::MaxTokens && outcome.text.len() >= 6).then_some((p, outcome))
        })
        .expect("a random model rarely ends within 12 tokens");

    // The default limit.
    let answer = post(json!({"prompt": prompt, "temperature": 0}));
    assert_eq!(answer["usage"]["completion_tokens"], 5);
    assert_eq!(answer["choices"][0]["finish_reason"], "length");

    // A stop sequence of the request, as a string and in an array, with and without streaming.
    let at = long.text.char_indices().nth(2).unwrap().0;
    let stop: String = long.text[at..].chars().take(2).collect();
    let before = &long.text[..long.text.find(&stop).unwrap()];
    for stops in [json!(stop), json!(["\u{1}never", stop])] {
        let body = json!({"prompt": prompt, "temperature": 0, "max_tokens": 12, "stop": stops});
        let answer = post(body.clone());
        assert_eq!(answer["choices"][0]["text"], before);
        assert_eq!(answer["choices"][0]["finish_reason"], "stop");
        let mut streaming = body;
        streaming["stream"] = json!(true);
        let chunks = server.post("/v1/completions", &streaming).chunks();
        let text: String = chunks.iter().map(|c| c["choices"][0]["text"].as_str().unwrap()).collect();
        assert_eq!(text, before);
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "stop");
    }

    // The context window caps the limit.
    let prompt = "q".repeat(CONTEXT - 10);
    let tokens = engine.prompt_token_count(&prompt);
    let (seed, _) = (0..200u64)
        .map(|seed| {
            let sampling = SamplingConfig { temperature: 0.8, top_k: 40, top_p: 0.9, seed };
            (seed, direct(&mut engine, &prompt, CONTEXT - tokens, &sampling, &[]))
        })
        .find(|(_, o)| o.stats.generated_tokens == CONTEXT - tokens)
        .expect("some seed fills the context window");
    let answer = post(json!({
        "prompt": prompt, "max_tokens": 100_000, "seed": seed, "temperature": 0.8, "top_k": 40, "top_p": 0.9
    }));
    assert_eq!(answer["usage"]["completion_tokens"].as_u64().unwrap() as usize, CONTEXT - tokens);
    assert_eq!(answer["usage"]["total_tokens"].as_u64().unwrap() as usize, CONTEXT);
    assert_eq!(answer["choices"][0]["finish_reason"], "length");

    // A prompt that fills the window leaves no room for an answer.
    let prompt = "q".repeat(CONTEXT - 1);
    assert_eq!(engine.prompt_token_count(&prompt), CONTEXT);
    let answer = post(json!({"prompt": prompt}));
    assert_eq!((answer["choices"][0]["text"].as_str(), answer["usage"]["completion_tokens"].as_u64()), (Some(""), Some(0)));
    assert_eq!(answer["choices"][0]["finish_reason"], "length");

    // The end-of-sequence token.
    let wild = |seed| SamplingConfig { temperature: 50.0, top_k: 0, top_p: 1.0, seed };
    let (seed, ended) = (0..2000u64)
        .map(|seed| (seed, direct(&mut engine, "end?", 60, &wild(seed), &[])))
        .find(|(_, o)| o.finish_reason == FinishReason::EndOfSequence)
        .expect("some seed produces the end-of-sequence token");
    let answer = post(json!({
        "prompt": "end?", "max_tokens": 60, "seed": seed, "temperature": 50, "top_k": 0, "top_p": 1
    }));
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");
    assert_eq!(answer["choices"][0]["text"], ended.text);
    assert_eq!(reported(&answer["usage"]), usage(&ended));
}

#[test]
fn a_seed_repeats_an_answer_and_without_one_answers_differ() {
    let model = Model::new(CONTEXT);
    let server = model.server(config());
    let text = |extra: Value| {
        let mut body = json!({"prompt": "dice", "max_tokens": 20, "temperature": 2, "top_k": 0, "top_p": 1});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        server.post("/v1/completions", &body).ok()["choices"][0]["text"].as_str().unwrap().to_string()
    };
    let seeded = text(json!({"seed": 77}));
    assert_eq!(text(json!({"seed": 77})), seeded);
    let want = direct(
        &mut model.engine(),
        "dice",
        20,
        &SamplingConfig { temperature: 2.0, top_k: 0, top_p: 1.0, seed: 77 },
        &[],
    );
    assert_eq!(seeded, want.text);
    let mut free: Vec<String> = (0..6).map(|_| text(json!({}))).collect();
    free.sort();
    free.dedup();
    assert!(free.len() > 1, "every request gets a seed of its own: {free:?}");
}

#[test]
fn the_cache_carries_over_between_requests() {
    let model = Model::new(CONTEXT);
    let server = model.server(config());
    let mut engine = model.engine();
    let post = |messages: &Value| {
        server.post("/v1/chat/completions", &json!({"messages": messages, "temperature": 0, "max_tokens": 8})).ok()
    };
    let first = json!([{"role": "user", "content": "first turn"}]);
    let answer = post(&first);
    assert_eq!(answer["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let reply = answer["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    let second = json!([
        {"role": "user", "content": "first turn"},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "second turn"}
    ]);
    let answer = post(&second);
    let cached = answer["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(cached >= 20, "the first question comes from the cache: {cached}");
    let want = chat_text(&mut engine, &[("user", "first turn"), ("assistant", &reply), ("user", "second turn")], 8);
    assert_eq!(answer["choices"][0]["message"]["content"], want.text);
}

#[test]
fn after_a_client_hangs_up_the_next_answer_is_unharmed() {
    const ROOM: usize = 4096;
    let model = Model::new(ROOM);
    let server = model.server(ServerConfig { max_queue: 4, ..config() });
    let mut engine = model.engine();
    let long = "a long prompt that the engine works on for a while. ".repeat(20);
    let want = direct(&mut engine, &long, 12, &SamplingConfig::greedy(), &[]);
    let body = json!({"prompt": long, "temperature": 0, "max_tokens": 12});
    for stream in [false, true] {
        // Hang up at once, in the prompt, and in the middle of a long answer.
        for wait in [0, 5, 50] {
            let mut endless = json!({
                "prompt": long, "max_tokens": ROOM, "temperature": 1.5, "top_k": 0, "seed": 1, "stream": stream
            });
            endless["stream"] = json!(stream);
            let connection = server.start_post("/v1/completions", &endless);
            std::thread::sleep(std::time::Duration::from_millis(wait));
            drop(connection);
            let answer = server.post("/v1/completions", &body).ok();
            assert_eq!(answer["choices"][0]["text"], want.text, "stream {stream}, after {wait} ms");
            assert_eq!(answer["usage"]["completion_tokens"].as_u64().unwrap() as usize, want.stats.generated_tokens);
        }
    }
}
