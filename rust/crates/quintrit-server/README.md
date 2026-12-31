# Quintrit Server (`quintrit-server`)

An HTTP server that serves one ternary GGUF model with a subset of the OpenAI API, built on the
[Quintrit](https://github.com/velurex-labs/quintrit) runtime (`quintrit-runtime`). Pure Rust; no C++ or Python runtime.

- `GET /health`, `GET /v1/models`, `GET /v1/models/{id}`, `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/responses`, `POST /v1/embeddings`
- with and without streaming (server-sent events)
- one request at a time, further ones in a bounded first-in, first-out queue
- a request is cancelled when its client disconnects
- the KV cache of the previous request is reused for the common prefix of the prompts
- on the CPU, or on an NVIDIA GPU with the cargo feature `cuda`
- OpenAI-compatible tool calling (`tools`, `tool_choice`, `tool_calls`, role `tool`) and reasoning (`reasoning_content`) for `Qwen3`, `Qwen3.5`, and `Nemotron-H` models
- OpenAI Responses API (`POST /v1/responses`) for clients that require `wire_api = "responses"` (such as Codex CLI and VS Code Copilot Chat with `apiType: "responses"`)

## Install and run

The program is part of the archives `quintrit-<platform>` of the
[releases](https://github.com/velurex-labs/quintrit/releases) from 0.3.0 on (Linux x86-64 and ARM64, Windows x86-64; they
run on the CPU). With Rust 1.98 or newer it installs from crates.io:

```bash
cargo install quintrit-server
quintrit-server --model path/to/model.gguf
```

From the `rust/` directory of the repository:

```bash
cargo build --release -p quintrit-server
./target/release/quintrit-server --model path/to/model.gguf
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is ternary computing?"}], "max_tokens": 64}'
```

For an NVIDIA GPU (compute capability 8.0 or newer, CUDA Toolkit 13.x to build; also
`cargo install quintrit-server --features cuda`):

```bash
cargo build --release -p quintrit-server --features cuda
./target/release/quintrit-server --model path/to/model.gguf --device cuda
```

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model <PATH>` | required | GGUF model file, or a directory that holds `ggml-model-i2_s.gguf` |
| `--host <ADDRESS>` | `127.0.0.1` | address to listen on |
| `--port <PORT>` | `8080` | TCP port; 0 takes a free port |
| `--api-key <KEY>` | `QUINTRIT_API_KEY` | require `Authorization: Bearer <KEY>` on `/v1` requests |
| `--cors-origin <ORIGIN>` | none | allow browser pages of this origin; `*` for all; repeatable |
| `--model-id <NAME>` | from the file | name of the model in the API |
| `--max-queue <N>` | `32` | requests that may wait while one is processed |
| `--max-body-bytes <N>` | `16777216` | maximum accepted HTTP request body size in bytes (16 MiB) |
| `--default-max-tokens <N>` | `512` | token limit of a request that names none |
| `--thinking <MODE>` | `auto` | default `<think>` policy when omitted by a request: `auto`, `on` or `off` |
| `--threads <N>` | CPU cores | worker threads |
| `--kernel <NAME>` | `quintrit` | `quintrit` (AVX2, NEON) or `quintrit_512` (AVX-512) |
| `--device <DEVICE>` | `cpu` | `cpu`, `cuda` or `cuda:<index>` |
| `--exact` | `false` | with `--device cuda`, use bit-identical `Exact` GPU mode instead of default `Fast` mode |
| `--context <N>` | `4096` | context window on a GPU (at most 7936) |

## API

**Taken from a request:** `messages` (roles `system`, `developer`, `user`, `assistant`, and `tool` on tool-capable
architectures; content as a string or text parts; `assistant` messages may carry `tool_calls` and `reasoning_content`),
`tools` (function tools, up to 256 per request, on `Qwen3`, `Qwen3.5`, and `Nemotron-H` models), `tool_choice` (`none`, `auto`, `required`, or
a named function), `parallel_tool_calls`, `reasoning_effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`),
`chat_template_kwargs.enable_thinking`, `prompt` (a string or an array with one string), `max_tokens`,
`max_completion_tokens`, `temperature` (0 to 100, default 0.7), `top_p` (0 to 1, default 0.9), `top_k` (default 40, 0
disables it), `seed`, `stop` (at most 16 strings of at most 256 bytes), `stream`, `stream_options.include_usage`.

**Ignored:** `model`, `frequency_penalty`, `presence_penalty` (the sampler has no penalties), and unknown fields,
including `suffix`.

**Refused with status 400:** `n` other than 1, legacy `functions` or `function_call`, `tools` or role `tool` on model
architectures without built-in tool calling (`BitNet`, `Falcon3`, `Llama`, `Qwen2`), `logprobs`, a `response_format`
other than `text`, `echo`, content parts other than text, token arrays as prompts, and a prompt that does not fit into
the context window.

**Responses** follow the OpenAI API. `finish_reason` is `stop` (end-of-sequence token or stop sequence), `length`
(token limit or full context window), or `tool_calls` (the assistant emitted one or more tool calls). Reasoning blocks
(`<think>...</think>`) are returned separately in `reasoning_content` on `message` and streaming `delta` objects.
When thinking is not explicitly configured, it stays off for plain chat requests and turns on automatically when active
`tools` are supplied. `usage` holds the token counts of the engine, with `prompt_tokens_details.cached_tokens` for the
prompt tokens taken from the KV cache. Errors have the shape `{"error": {"message", "type", "code"}}` with status 400,
401, 404, 429 (queue full) or 500. A stream that fails ends with an event that holds such an object.

A chat is formatted with the format that the runtime has built in for the family of the model, not with the template
stored in the file.

## Security

The server listens on the loopback interface by default and warns when it listens elsewhere without an API key. It
speaks plain HTTP: put a reverse proxy with TLS in front of it on networks you do not trust. Cross-origin access is off
unless allowed, request bodies are limited to 16 MiB by default (configurable with `--max-body-bytes`) and must be
declared as `application/json`, and the log never holds the content of requests or answers.

## Library use

The binary is a thin wrapper around the library, which can serve an engine inside another program:

```rust,no_run
use quintrit_runtime::InferenceEngine;
use quintrit_server::{Server, ServerConfig};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = ServerConfig { model_id: "my-model".to_string(), ..ServerConfig::default() };
    // The closure runs on the worker thread, which owns the engine from then on.
    let server = Server::start(config, || InferenceEngine::load_from_gguf("model.gguf", 8, None))?;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
    server.serve(listener, async { let _ = tokio::signal::ctrl_c().await; }).await?;
    Ok(())
}
```

`Server::router` gives the routes as an `axum::Router` for an application of your own, and the trait `Backend` lets
something other than `InferenceEngine` generate the text.

## License

Apache License 2.0; see `LICENSE` and `NOTICE`.
