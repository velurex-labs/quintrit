//! Routes, authentication, cross-origin policy and the checks of a request.

mod common;

use common::*;
use quintrit_server::{Server, ServerConfig, MAX_REQUEST_BYTES};
use serde_json::{json, Value};

fn config() -> ServerConfig {
    ServerConfig { model_id: "synthetic-model".to_string(), ..ServerConfig::default() }
}

fn chat(extra: Value) -> Value {
    let mut body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 3, "temperature": 0});
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    body
}

#[test]
fn health_models_and_unknown_routes() {
    let model = Model::new(64);
    let server = model.server(config());
    assert_eq!(server.get("/health").ok(), json!({"status": "ok"}));

    let models = server.get("/v1/models").ok();
    assert_eq!(models["object"], "list");
    assert_eq!(models["data"].as_array().unwrap().len(), 1);
    let card = &models["data"][0];
    assert_eq!((card["id"].as_str(), card["object"].as_str()), (Some("synthetic-model"), Some("model")));
    assert_eq!(card["owned_by"], "quintrit");
    assert!(card["created"].as_u64().unwrap() > 1_700_000_000);

    let card_by_id = server.get("/v1/models/synthetic-model").ok();
    assert_eq!(card_by_id["id"], "synthetic-model");
    assert_eq!(card_by_id["object"], "model");
    assert!(card_by_id.get("reasoning_efforts").is_none(), "non-reasoning arch should omit reasoning_efforts");

    for (method, path) in [
        ("GET", "/"),
        ("GET", "/v1/unknown"),
        ("GET", "/v1/models/other-model"),
        ("GET", "/v1/chat/completions"),
        ("POST", "/v1/models"),
        ("POST", "/completion"),
        ("DELETE", "/health"),
    ] {
        let response = server.request(method, path, &[], b"").response();
        assert_eq!(response.error(404), "not_found", "{method} {path}");
    }
}

#[test]
fn the_api_key_protects_everything_under_v1() {
    let model = Model::new(64);
    let server = model.server(ServerConfig { api_key: Some("sk-test".to_string()), ..config() });
    let get = |path: &str, authorization: Option<&str>| {
        let headers: Vec<(&str, &str)> = authorization.iter().map(|a| ("Authorization", *a)).collect();
        server.request("GET", path, &headers, b"").response()
    };

    assert_eq!(get("/health", None).status, 200, "the health check stays open");
    for authorization in
        [None, Some("Bearer wrong"), Some("Bearer "), Some("Bearer sk-test2"), Some("sk-test"), Some("Basic sk-test")]
    {
        for path in ["/v1/models", "/v1/unknown", "/v1/chat/completions", "/v1"] {
            let response = get(path, authorization);
            assert_eq!(response.error(401), "invalid_api_key", "{path} {authorization:?}");
            assert_eq!(response.header("www-authenticate"), Some("Bearer"));
        }
    }
    assert_eq!(server.post("/v1/chat/completions", &chat(json!({}))).status, 401);
    assert_eq!(server.post("/v1/completions", &json!({"prompt": "a"})).status, 401);

    assert_eq!(get("/v1/models", Some("Bearer sk-test")).status, 200);
    assert_eq!(get("/v1/models", Some("bearer sk-test")).status, 200, "the scheme is case-insensitive");
    let headers = [("Content-Type", "application/json"), ("Authorization", "Bearer sk-test")];
    let body = chat(json!({})).to_string();
    server.request("POST", "/v1/chat/completions", &headers, body.as_bytes()).response().ok();
}

#[test]
fn cross_origin_access_is_off_unless_allowed() {
    let model = Model::new(64);
    let origin = "http://localhost:3000";
    let preflight = |server: &TestServer, from: &str| {
        let headers = [
            ("Origin", from),
            ("Access-Control-Request-Method", "POST"),
            ("Access-Control-Request-Headers", "authorization,content-type,x-client-header"),
        ];
        server.request("OPTIONS", "/v1/chat/completions", &headers, b"").response()
    };

    let closed = model.server(config());
    let response = preflight(&closed, origin);
    assert!(response.header("access-control-allow-origin").is_none());
    let response = closed.request("GET", "/v1/models", &[("Origin", origin)], b"").response();
    assert!(response.header("access-control-allow-origin").is_none());

    let server = model.server(ServerConfig {
        api_key: Some("k".to_string()),
        cors_origins: vec![origin.to_string()],
        ..config()
    });
    // A preflight request carries no key and is answered all the same.
    let response = preflight(&server, origin);
    assert_eq!(response.status, 200, "{response:?}");
    assert_eq!(response.header("access-control-allow-origin"), Some(origin));
    assert!(response.header("access-control-allow-headers").unwrap().contains("x-client-header"));
    // An error must be readable by the page as well.
    let response = server.request("GET", "/v1/models", &[("Origin", origin)], b"").response();
    assert_eq!((response.status, response.header("access-control-allow-origin")), (401, Some(origin)));
    assert!(preflight(&server, "http://example.org").header("access-control-allow-origin").is_none());

    let any = model.server(ServerConfig { cors_origins: vec!["*".to_string()], ..config() });
    assert_eq!(preflight(&any, "http://example.org").header("access-control-allow-origin"), Some("*"));

    let bad = ServerConfig { cors_origins: vec!["a\nb".to_string()], ..config() };
    let path = model.path.clone();
    assert!(Server::start(bad, move || quintrit_runtime::InferenceEngine::load_from_gguf(path, 1, None)).is_err());
}

#[test]
fn a_loading_error_is_returned() {
    let error = Server::start(config(), || {
        quintrit_runtime::InferenceEngine::load_from_gguf("no-such-model.gguf", 1, None)
    })
    .err()
    .expect("the file does not exist");
    assert!(!error.is_empty());
}

#[test]
fn requests_are_checked() {
    let model = Model::new(64);
    let server = model.server(config());
    for path in ["/v1/chat/completions", "/v1/completions"] {
        let send = |headers: &[(&str, &str)], body: &[u8]| server.request("POST", path, headers, body).response();
        let json_header = [("Content-Type", "application/json")];
        // A page of another origin can send these without a preflight request; they must not start anything.
        for headers in [&[][..], &[("Content-Type", "text/plain")]] {
            assert_eq!(send(headers, b"{}").error(400), "invalid_content_type");
        }
        assert_eq!(send(&json_header, b"{not json").error(400), "invalid_json");
        assert_eq!(send(&json_header, b"").error(400), "invalid_json");
        assert_eq!(send(&json_header, b"[1]").error(400), "invalid_value");
        assert_eq!(send(&json_header, b"{}").error(400), "invalid_value");
    }

    let large = chat(json!({"padding": "x".repeat(MAX_REQUEST_BYTES)}));
    assert_eq!(server.post("/v1/chat/completions", &large).error(400), "request_too_large");
    let fits = chat(json!({"padding": "x".repeat(MAX_REQUEST_BYTES / 2)}));
    server.post("/v1/chat/completions", &fits).ok();

    for (extra, code) in [
        (json!({"temperature": 1000}), "invalid_value"),
        (json!({"top_p": 2}), "invalid_value"),
        (json!({"max_tokens": 0}), "invalid_value"),
        (json!({"stop": vec!["a"; 17]}), "invalid_value"),
        (json!({"n": 2}), "unsupported_parameter"),
        (json!({"tools": [{"type": "function", "function": {"name": "f"}}]}), "unsupported_parameter"),
        (json!({"logprobs": true}), "unsupported_parameter"),
        (json!({"response_format": {"type": "json_object"}}), "unsupported_parameter"),
        (json!({"echo": true}), "unsupported_parameter"),
        (json!({"messages": [{"role": "tool", "content": "x"}]}), "unsupported_parameter"),
        (json!({"messages": []}), "invalid_value"),
    ] {
        for stream in [false, true] {
            let mut body = chat(extra.clone());
            body["stream"] = json!(stream);
            assert_eq!(server.post("/v1/chat/completions", &body).error(400), code, "{extra}");
        }
    }
    let tokens = server.post("/v1/completions", &json!({"prompt": [1, 2, 3]}));
    assert_eq!(tokens.error(400), "unsupported_parameter");

    // A prompt that does not fit is refused with a status, also where the answer would have been a stream.
    for stream in [false, true] {
        let body = json!({"prompt": "y".repeat(64), "stream": stream});
        assert_eq!(server.post("/v1/completions", &body).error(400), "context_length_exceeded");
        let body = json!({"messages": [{"role": "user", "content": "y".repeat(64)}], "stream": stream});
        assert_eq!(server.post("/v1/chat/completions", &body).error(400), "context_length_exceeded");
    }
    // The server is as good as before.
    server.post("/v1/chat/completions", &chat(json!({}))).ok();
}
