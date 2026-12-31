# The HTTP server (`quintrit-server`)

`quintrit-server` loads one GGUF model and serves it over HTTP with a subset of the OpenAI API, so that chat
front ends, editor extensions and OpenAI client libraries can use a local model. It is the binary of the crate
[`quintrit-server`](../../rust/crates/quintrit-server/README.md).

## Get and run

The archives `quintrit-<platform>` of release 0.3.0 and later hold `quintrit-server` next to the `quintrit`
command-line tool: unpack and run, no Rust toolchain is needed ([`../../examples/cli/`](../../examples/cli/README.md)
lists the archives). These programs run on the CPU.

```bash
./quintrit-linux-x86_64/quintrit-server --model path/to/model.gguf
# Windows: .\quintrit-windows-x86_64\quintrit-server.exe --model path\to\model.gguf
```

With Rust 1.98 or newer the server also installs from crates.io (`cargo install quintrit-server`, with
`--features cuda` for an NVIDIA GPU), or builds from [`rust/`](../../rust/):

```bash
cargo build --release -p quintrit-server
./target/release/quintrit-server --model path/to/model.gguf
```

The server prints the address when the model is loaded (by default `http://127.0.0.1:8080`, reachable from this machine
only). Ctrl+C shuts it down: it stops accepting requests, ends the open ones with an error and exits. A second Ctrl+C
exits at once.

A first request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is ternary computing?"}], "max_tokens": 64}'
```

More requests are in [`../../examples/server/`](../../examples/server/README.md).

## Options

| Option | Meaning |
|---|---|
| `--model <PATH>` | GGUF model file, or a directory that holds `ggml-model-i2_s.gguf`. Required. |
| `--host <ADDRESS>` | Address to listen on (default `127.0.0.1`). `0.0.0.0` accepts connections from the network. |
| `--port <PORT>` | TCP port (default 8080; 0 takes a free port). |
| `--api-key <KEY>` | Require `Authorization: Bearer <KEY>` on every `/v1` request. Without the option the environment variable `QUINTRIT_API_KEY` is used; without both every request is accepted. |
| `--cors-origin <ORIGIN>` | Allow browser pages of this origin to call the API, for example `http://localhost:3000`; `*` allows every origin. Can be repeated. Without it there is no cross-origin access. |
| `--model-id <NAME>` | Name of the model in the API. Default: the file name without its extension, or the name of the directory for files named `ggml-model*`. |
| `--max-queue <N>` | Requests that may wait while one is processed (default 32). |
| `--default-max-tokens <N>` | Token limit of a request that names none (default 512). |
| `--threads <N>` | Worker threads (default: the number of CPU cores). |
| `--kernel <NAME>` | `quintrit` (default; AVX2 and NEON) or `quintrit_512` (AVX-512). See [`../kernels.md`](../kernels.md). |
| `--device <DEVICE>` | `cpu` | `cpu`, `cuda` or `cuda:<index>` (build with `--features cuda`, see [`gpu.md`](gpu.md)) |
| `--exact` | `false` | with `--device cuda`, use bit-identical `Exact` GPU mode instead of default `Fast` mode |
| `--context <N>` | Context window in tokens on a GPU (default 4096, at most 7936). On the CPU the context window is the one of the model. |

## Endpoints

| Endpoint | Content |
|---|---|
| `GET /health` | `{"status": "ok"}` once the model is loaded. Needs no API key. |
| `GET /v1/models` | The one model of the server. |
| `POST /v1/chat/completions` | An answer to a conversation. |
| `POST /v1/completions` | The continuation of a text, without any chat format. |
| `POST /v1/embeddings` | Dense embedding vector(s) for one or more strings. |

The generation `POST` endpoints answer with one JSON object, or, with `"stream": true`, with server-sent events.
`POST /v1/embeddings` returns a JSON list of float vectors. The header `Content-Type: application/json` is required.

### Embeddings (`POST /v1/embeddings`)

Extracts pooled hidden states without running the vocabulary projection (`lm_head`), so it works on CPU models with
decoder-only architectures such as `BitNet-embedding-0.6B` (Qwen3-based SubLN), Qwen3, Falcon3, and LLaMA.

```bash
curl http://127.0.0.1:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["What is ternary computing?", "Local offline RAG"], "pooling": "last", "normalize": true}'
```

| Field | Meaning |
|---|---|
| `input` | Required. A string or a non-empty array of strings. Token arrays are refused. |
| `pooling` | Optional Quintrit extension: `"last"` (default, standard for causal decoder-only models), `"mean"`, or `"cls"`. |
| `normalize` | Optional Quintrit extension: L2-normalize each output vector to unit length (default `true`). |
| `encoding_format` | Optional. Only `"float"` (default) is supported. |
| `dimensions` | Refused with status 400: the model's full `hidden_size` is returned. |
| `model` | Accepted and ignored: responses report the server's model id. |

Response:

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "embedding": [0.012, -0.034, "..."], "index": 0},
    {"object": "embedding", "embedding": [-0.008, 0.021, "..."], "index": 1}
  ],
  "model": "bitnet-embedding-0.6b",
  "usage": {"prompt_tokens": 14, "total_tokens": 14}
}
```

## Request fields

| Field | Meaning |
|---|---|
| `messages` | Chat only. Objects with a `role` (`system`, `developer` which counts as `system`, `user`, `assistant`, and `tool` on tool-capable architectures) and a `content`: a string, an array of `{"type": "text", "text": "..."}` parts (joined as they are), or `null` on an `assistant` message that carries `tool_calls`. `assistant` messages may also carry `reasoning_content` and `tool_calls`. Other part types (images, audio) are refused. |
| `tools` | Chat only, on `Qwen3`, `Qwen3.5`, and `Nemotron-H` models. Array of up to 64 function tool objects (`{"type": "function", "function": {"name", "description"?, "parameters"?}}`). |
| `tool_choice` | Chat only. `"none"`, `"auto"` (default when `tools` is non-empty), `"required"`, or `{"type": "function", "function": {"name": "..."}}`. |
| `parallel_tool_calls` | Chat only. Boolean (accepted and validated). |
| `reasoning_effort` | Chat only. `"none"`, `"low"`, `"medium"`, `"high"`, or `"xhigh"`. Controls `<think>...</think>` generation; defaults to off for plain chat and on when active `tools` are supplied. |
| `chat_template_kwargs.enable_thinking` | Chat only. Boolean override to explicitly enable or disable `<think>...</think>` generation. |
| `prompt` | Completions only. A string, or an array with exactly one string. Token arrays are refused. |
| `max_tokens`, `max_completion_tokens` | Token limit of the answer, at least 1; `max_completion_tokens` wins if both are sent. The space left in the context window caps it. |
| `temperature` | 0 to 100 (default 0.7). 0 is greedy, deterministic decoding. |
| `top_p` | 0 to 1 (default 0.9). |
| `top_k` | 0 disables the filter (default 40). |
| `seed` | Integer. The same seed and request give the same answer; without a seed every request gets a different one. |
| `stop` | A string or up to 16 strings of at most 256 bytes each. The answer ends before the first one that appears. |
| `stream` | `true` for server-sent events. |
| `stream_options.include_usage` | `true` adds a last chunk with the token counts. |
| `model` | Accepted and ignored: there is one model. Responses report the model id of the server. |
| `frequency_penalty`, `presence_penalty` | Accepted and **ignored**: the sampler has no penalties. |

A field with the value `null` counts as absent. Unknown fields are ignored, including `suffix`: fill-in-the-middle
completion is not supported.

Fields that would change the structure of the answer are refused with status 400 rather than dropped: `n` other than 1,
legacy `functions` or `function_call`, `tools` or role `tool` on model architectures without built-in tool calling
(`BitNet`, `Falcon3`, `Llama`, `Qwen2`), `logprobs`, a `response_format` other than `text`, and `echo`.

## Responses

A chat answer:

```json
{
  "id": "chatcmpl-4c1f0f6a2b9d7e35",
  "object": "chat.completion",
  "created": 1795680000,
  "model": "bitnet-b1.58-2B-4T",
  "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "..."}, "logprobs": null, "finish_reason": "stop"}
  ],
  "usage": {
    "prompt_tokens": 16,
    "completion_tokens": 42,
    "total_tokens": 58,
    "prompt_tokens_details": {"cached_tokens": 0}
  }
}
```

- `finish_reason` is `stop` when the model produced its end-of-sequence token or a stop sequence appeared, `length`
  when the token limit or the end of the context window was reached, and `tool_calls` when the assistant emitted one or
  more tool calls.
- When thinking is enabled (or emitted), `<think>...</think>` content is separated into `reasoning_content` on
  `message` and streaming `delta` objects so `content` holds only the final user-facing text (or `null` when the
  assistant only calls tools).
- `usage` holds the token counts of the engine. `cached_tokens` are prompt tokens that were taken from the KV cache of
  the previous request instead of being computed.
- A chat stream starts with a chunk that carries the role, then one chunk per piece of text, a chunk with the
  `finish_reason`, the usage chunk if it was requested, and `data: [DONE]`. A completion stream is the same without the
  role chunk. If the generation fails, the stream ends with an event that holds an error object, without `[DONE]`.

### Errors

Errors have the shape `{"error": {"message": "...", "type": "...", "code": "..."}}`.

| Status | `code` | Cause |
|---|---|---|
| 400 | `invalid_value` | A field is missing, has the wrong type or is out of range. |
| 400 | `unsupported_parameter` | A feature the server does not have, such as tools. |
| 400 | `context_length_exceeded` | The prompt does not fit into the context window. |
| 400 | `invalid_json`, `invalid_content_type` | The body is not JSON, or not declared as JSON. |
| 400 | `request_too_large` | The body is larger than 1 MiB. |
| 401 | `invalid_api_key` | Missing or wrong API key. |
| 404 | `not_found` | Unknown route or method. |
| 429 | `queue_full` | Too many requests are waiting. |
| 500 | `server_error`, `server_shutting_down` | The generation failed, or the server is shutting down. |

## One request at a time

The server processes one request at a time with all threads of the model. Further requests wait in a first-in,
first-out queue of `--max-queue` places and receive their response, headers included, when their turn comes; give
clients a timeout that allows for it. A request whose client disconnects is cancelled: a waiting one leaves the queue,
a running one stops after the step it is computing, also while the prompt is being processed: a step is a token of the
answer, or a step of the prompt (below).

The KV cache of the previous request is kept, and a request computes only what follows the part its prompt shares with
it. In the next turn of a chat that is the new question and, with the chat formats of the BitNet and Qwen3 families,
the previous answer as well. Requests of another conversation in between replace the cache. The hybrid models (Qwen3.5
and Nemotron-H families) can reuse it only when the new prompt continues the whole previous sequence, which their chat
format does not do: a chat computes the whole conversation in every turn. The answer never depends on what the cache
held.

A prompt is processed in steps of up to 256 tokens on a GPU and of up to 64 tokens on a CPU with a batched prompt pass
(AVX-512 VNNI, or the ARM NEON dot product); other CPUs process it one token at a time. A long prompt takes a while
before the first piece of text appears.

## Chat format

The server formats a conversation with the format that the runtime has built in for the family of the model; it does not
evaluate the template stored in the GGUF file. A chat also stops at the sequences that would begin the next turn in
that format. Use `/v1/completions` to apply a format of your own.

## Security

- The server listens on `127.0.0.1` unless `--host` says otherwise, and prints a warning when it listens on another
  address without an API key.
- With an API key, every request under `/v1/` needs it; `/health` stays open.
- The server speaks plain HTTP. For access over a network that you do not trust, put a reverse proxy with TLS in front.
- Cross-origin access from web pages is off unless `--cors-origin` allows it. Without an API key, a hostile web page can
  still try to reach a local server through DNS rebinding; set a key if that matters to you.
- The request body, the stop sequences and the sampling parameters are bounded. There is no rate limit apart from the
  queue.
- The log names token counts and timings, never the content of requests or answers.

## Clients

Every client needs the base URL `http://127.0.0.1:8080/v1` and the API key of the server; without a key on the server,
clients that insist on one accept any text.

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
stream = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "What is ternary computing?"}],
    max_tokens=64,
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

A complete program is [`../../examples/server/client.py`](../../examples/server/client.py).

### Open WebUI

[Open WebUI](https://docs.openwebui.com) in a container reaches a server on the same machine as
`host.docker.internal`:

```bash
docker run -d -p 127.0.0.1:3000:8080 --add-host=host.docker.internal:host-gateway \
  -e OPENAI_API_BASE_URL=http://host.docker.internal:8080/v1 -e OPENAI_API_KEY=none \
  -e ENABLE_OLLAMA_API=false -e WEBUI_AUTH=False \
  -e 'DEFAULT_MODEL_METADATA={"capabilities":{"builtin_tools":false}}' \
  -v open-webui:/app/backend/data --name open-webui ghcr.io/open-webui/open-webui:main-slim
```

Then open <http://localhost:3000>. `WEBUI_AUTH=False` switches the login off, which suits a single user on this machine
only. With Docker Desktop a server on `127.0.0.1` is reachable from the container; with Docker Engine on Linux let the
server listen on an address the container can reach (for example `--host 0.0.0.0` together with an API key).

**Switch off the built-in tools of Open WebUI.** The variable `DEFAULT_MODEL_METADATA` above does that
for a new installation. In an existing one, open the model in the admin settings (Models, then the edit button), and
under Features switch off *Builtin Tools*. Do not attach tools to the model or to a chat either. This was tried with
Open WebUI 0.13.5.

Besides the answers, Open WebUI asks the model for chat titles and follow-up suggestions. These requests wait in the same
queue and replace the KV cache; they can be switched off in the interface settings of Open WebUI.

### Continue (Visual Studio Code)

Add the model to the configuration of [Continue](https://docs.continue.dev) (`~/.continue/config.yaml`, on Windows
`%USERPROFILE%\.continue\config.yaml`):

```yaml
name: Local Quintrit
version: 1.0.0
schema: v1
models:
  - name: Quintrit
    provider: openai
    model: local
    apiBase: http://127.0.0.1:8080/v1
    apiKey: none
    roles:
      - chat
      - edit
      - apply
    defaultCompletionOptions:
      contextLength: 4096
      maxTokens: 512
```

Set `contextLength` to the context window that the server prints when it starts, or to less. Chat and edit work. Autocomplete needs fill-in-the-middle completion,
which the server does not support.

## From Rust

The library of the crate runs the same server inside your program; see the
[README of the crate](../../rust/crates/quintrit-server/README.md#library-use).
