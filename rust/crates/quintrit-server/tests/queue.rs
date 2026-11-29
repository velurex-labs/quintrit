//! One request at a time: order and limit of the queue, cancellation by hang-up wherever a request is, failures and the
//! orderly end. A backend that waits for the commands of the test stands in for the engine.

mod common;

use common::*;
use quintrit_runtime::FinishReason;
use quintrit_server::ServerConfig;
use serde_json::{json, Value};
use std::thread::sleep;

fn config(max_queue: usize) -> ServerConfig {
    ServerConfig { max_queue, default_max_tokens: 50, ..ServerConfig::default() }
}

fn request(prompt: &str, stream: bool) -> Value {
    json!({"prompt": prompt, "stream": stream})
}

const PATH: &str = "/v1/completions";

#[test]
fn what_reaches_the_backend() {
    let (server, script) = Script::server(config(4));
    let connection = server.start_post(
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": " hi "}], "stop": "END", "seed": 3, "max_tokens": 1000}),
    );
    let prompt = "User: hi<|eot_id|>Assistant: ";
    assert_eq!(
        script.next(),
        Seen::Began {
            prompt: prompt.to_string(),
            max_tokens: SCRIPTED_CONTEXT - prompt.len(),
            seed: 3,
            stops: ["<|eot_id|>", "<|end_of_text|>", "END"].map(String::from).to_vec(),
        }
    );
    script.send(Command::Text("Hello"));
    script.send(Command::Finish(FinishReason::EndOfSequence));
    let answer = connection.response().ok();
    assert_eq!(answer["choices"][0]["message"]["content"], "Hello");
    assert_eq!(answer["choices"][0]["finish_reason"], "stop");

    // Requests without a seed get different ones.
    let seeds: Vec<u64> = (0..3)
        .map(|_| {
            let connection = server.start_post(PATH, &request("p", false));
            let Seen::Began { seed, max_tokens, stops, .. } = script.next() else { panic!("a generation") };
            assert_eq!((max_tokens, stops.len()), (50, 0), "a completion has no stop sequences of its own");
            script.send(Command::Finish(FinishReason::MaxTokens));
            assert_eq!(connection.response().ok()["choices"][0]["finish_reason"], "length");
            seed
        })
        .collect();
    assert!(seeds[0] != seeds[1] && seeds[1] != seeds[2] && seeds[0] != seeds[2], "{seeds:?}");
}

#[test]
fn requests_run_one_at_a_time_in_the_order_they_arrive() {
    let (server, script) = Script::server(config(3));
    let connections: Vec<Connection> = ["a", "b", "c", "d"]
        .iter()
        .map(|p| {
            let connection = server.start_post(PATH, &request(p, p == &"c"));
            sleep(SETTLE);
            connection
        })
        .collect();
    assert_eq!(server.post(PATH, &request("e", false)).error(429), "queue_full");
    assert_eq!(server.post(PATH, &request("e", true)).error(429), "queue_full");
    assert_eq!(server.get("/health").status, 200, "other routes answer while the engine is busy");
    assert_eq!(server.get("/v1/models").status, 200);
    for (prompt, connection) in ["a", "b", "c", "d"].iter().zip(connections) {
        assert_eq!(script.began(), *prompt);
        script.nothing_happens();
        script.send(Command::Finish(FinishReason::MaxTokens));
        assert_eq!(connection.response().status, 200);
    }
    // The queue is empty again.
    let connection = server.start_post(PATH, &request("e", false));
    assert_eq!(script.began(), "e");
    script.send(Command::Finish(FinishReason::MaxTokens));
    connection.response().ok();
}

#[test]
fn without_waiting_places_a_second_request_is_refused() {
    let (server, script) = Script::server(config(0));
    let first = server.start_post(PATH, &request("a", false));
    assert_eq!(script.began(), "a");
    assert_eq!(server.post(PATH, &request("b", false)).error(429), "queue_full");
    script.send(Command::Finish(FinishReason::MaxTokens));
    first.response().ok();
    let next = server.start_post(PATH, &request("c", false));
    assert_eq!(script.began(), "c", "the place is free as soon as the answer is there");
    script.send(Command::Finish(FinishReason::MaxTokens));
    next.response().ok();
}

#[test]
fn hanging_up_cancels_a_running_request() {
    let (server, script) = Script::server(config(2));
    for stream in [false, true] {
        // Before any text: the client waits for the prompt to be computed.
        let connection = server.start_post(PATH, &request("quiet", stream));
        assert_eq!(script.began(), "quiet");
        drop(connection);
        assert_eq!(script.next(), Seen::Cancelled { prompt: "quiet".to_string() }, "stream {stream}");
    }
    // In the middle of a stream.
    let mut connection = server.start_post(PATH, &request("talking", true));
    assert_eq!(script.began(), "talking");
    script.send(Command::Text("first words"));
    connection.wait_for("first words");
    drop(connection);
    assert_eq!(script.next(), Seen::Cancelled { prompt: "talking".to_string() });
}

#[test]
fn hanging_up_removes_a_waiting_request() {
    for stream in [false, true] {
        let (server, script) = Script::server(config(1));
        let first = server.start_post(PATH, &request("a", false));
        assert_eq!(script.began(), "a");
        let second = server.start_post(PATH, &request("b", stream));
        sleep(SETTLE);
        assert_eq!(server.post(PATH, &request("c", false)).error(429), "queue_full");
        drop(second);
        sleep(SETTLE);
        let third = server.start_post(PATH, &request("d", false));
        sleep(SETTLE);
        script.send(Command::Finish(FinishReason::MaxTokens));
        first.response().ok();
        assert_eq!(script.began(), "d", "the cancelled request never starts (stream {stream})");
        script.send(Command::Finish(FinishReason::MaxTokens));
        third.response().ok();
    }
}

#[test]
fn text_arrives_while_the_generation_runs() {
    let (server, script) = Script::server(config(1));
    let mut connection = server.start_post(
        "/v1/chat/completions",
        &json!({"messages": [{"role": "user", "content": "x"}], "stream": true}),
    );
    script.began();
    connection.wait_for("\"role\":\"assistant\"");
    for piece in ["one", " two\n", "\"three\""] {
        script.send(Command::Text(piece));
        connection.wait_for(&serde_json::to_string(piece).unwrap());
    }
    script.send(Command::Finish(FinishReason::ContextFull));
    let chunks = connection.response().chunks();
    assert_eq!(chunks.len(), 5, "the role, three pieces and the end");
    assert_eq!(chunks[4]["choices"][0]["finish_reason"], "length");
}

#[test]
fn a_failed_generation_is_an_error() {
    let (server, script) = Script::server(config(2));
    let connection = server.start_post(PATH, &request("a", false));
    script.began();
    script.send(Command::Fail("the device is gone"));
    let response = connection.response();
    assert_eq!(response.error(500), "server_error");
    assert!(response.body.contains("the device is gone"));

    // In a stream the error is an event, and nothing follows it.
    let connection = server.start_post(PATH, &request("b", true));
    script.began();
    script.send(Command::Text("so far"));
    script.send(Command::Fail("the device is gone"));
    let events = connection.response().events();
    assert_eq!(events.len(), 2, "{events:?}");
    let error: Value = serde_json::from_str(&events[1]).unwrap();
    assert_eq!(error["error"]["type"], "server_error");
    assert_eq!(error["error"]["code"], "server_error");

    // The next request runs.
    let connection = server.start_post(PATH, &request("c", false));
    script.began();
    script.send(Command::Finish(FinishReason::MaxTokens));
    connection.response().ok();
}

#[test]
fn a_worker_that_dies_fails_every_request() {
    let (server, script) = Script::server(config(2));
    let first = server.start_post(PATH, &request("a", false));
    script.began();
    let second = server.start_post(PATH, &request("b", false));
    sleep(SETTLE);
    script.send(Command::Panic);
    assert_eq!(first.response().error(500), "server_error");
    assert_eq!(second.response().error(500), "server_error");
    assert_eq!(server.post(PATH, &request("c", false)).error(500), "server_error");
    assert_eq!(server.get("/health").error(500), "server_error");
}

#[test]
fn shutting_down_fails_the_open_requests_and_ends() {
    for stream in [false, true] {
        let (mut server, script) = Script::server(config(2));
        let mut running = server.start_post(PATH, &request("a", stream));
        script.began();
        if stream {
            script.send(Command::Text("begun"));
            running.wait_for("begun");
        }
        let waiting = server.start_post(PATH, &request("b", false));
        sleep(SETTLE);
        server.shut_down();
        assert_eq!(waiting.response().error(500), "server_shutting_down");
        let response = running.response();
        if stream {
            let events = response.events();
            let error: Value = serde_json::from_str(events.last().unwrap()).unwrap();
            assert_eq!(error["error"]["code"], "server_shutting_down", "{events:?}");
        } else {
            assert_eq!(response.error(500), "server_shutting_down");
        }
        assert_eq!(script.next(), Seen::Cancelled { prompt: "a".to_string() });
        let started = std::time::Instant::now();
        server.join();
        assert!(started.elapsed() < quintrit_server::SHUTDOWN_GRACE, "nothing is left to wait for");
        assert!(std::net::TcpStream::connect(server.address).is_err(), "the port is closed");
    }
}
