# Connecting AI Clients to `quintrit-server`

`quintrit-server` exposes an OpenAI-compatible HTTP API (`/v1/models`, `/v1/models/{id}`, `/v1/chat/completions`,
`/v1/completions`, `/v1/responses`, `/v1/embeddings`). Tool calling and `<think>...</think>` reasoning are available on
`Qwen3`, `Qwen3.5`, and `Nemotron-H` models; other architectures (`BitNet`, `Falcon3`, `Llama`, `Qwen2`) serve plain
chat and text completions.

Start the server:

```bash
quintrit-server --model path/to/model.gguf --port 8080 --default-max-tokens 2048
```

For GPU inference (built with `--features cuda`):

```bash
quintrit-server --model path/to/model.gguf --port 8080 --device cuda --context 7936 --default-max-tokens 2048
```

## AnythingLLM (`Generic OpenAI`)

1. In AnythingLLM settings, select **Generic OpenAI** as the LLM provider.
2. Set:
   - **Base URL**: `http://127.0.0.1:8080/v1`
   - **Model Name**: the ID printed by `quintrit-server` (also returned by `GET /v1/models`)
   - **API Key**: any non-empty value when the server runs without `--api-key`, or the configured `--api-key`
   - **Max Tokens**: e.g. `2048`
   - **Token Context Window**: match the model's context window (or `--context` on GPU)
3. `quintrit-server` returns `reasoning_efforts` on `GET /v1/models?detailed=true` for reasoning-capable architectures,
   so AnythingLLM can discover reasoning levels automatically and render `<think>` blocks from `reasoning_content`.
4. To enable thinking for plain chat (without active tools), start the server with `--thinking on` or choose a
   reasoning effort in AnythingLLM.
5. For RAG embeddings via **Generic OpenAI**, run a second `quintrit-server` instance serving an embedding GGUF model
   and point `EMBEDDING_BASE_PATH` to it. The default 16 MiB body limit accommodates batched embedding requests.

## VS Code Copilot Chat (Custom Endpoint)

Add an entry to your VS Code `chatLanguageModels.json` (accessible via **Chat: Manage Language Models**):

```json
[
  {
    "name": "Quintrit Local",
    "vendor": "customendpoint",
    "apiType": "chat-completions",
    "apiKey": "unused",
    "models": [
      {
        "id": "your-model-id",
        "name": "Quintrit Local Model",
        "url": "http://127.0.0.1:8080/v1/chat/completions",
        "toolCalling": true,
        "vision": false,
        "streaming": true,
        "thinking": true,
        "supportsReasoningEffort": ["none", "minimal", "low", "medium", "high", "xhigh"],
        "maxInputTokens": 4096,
        "maxOutputTokens": 2048
      }
    ]
  }
]
```

You can also use `"apiType": "responses"` with `"url": "http://127.0.0.1:8080/v1/responses"`.
Up to 256 tools per request and dotted MCP tool names (for example `mcp.read_file`) are accepted.

## OpenAI Codex CLI / VS Code Extension

Codex requires the OpenAI Responses API (`wire_api = "responses"`). Add a custom provider to
`~/.codex/config.toml` (or `%USERPROFILE%\.codex\config.toml` on Windows):

```toml
model = "your-model-id"
model_provider = "quintrit"
model_reasoning_effort = "medium"

[model_providers.quintrit]
name = "Quintrit Local"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
env_key = "QUINTRIT_API_KEY"
```

Export `QUINTRIT_API_KEY` (any dummy value if the server runs without `--api-key`, or the matching key if configured).
Codex sends stateless requests with the full conversation history in `input`; `previous_response_id` is not supported.

## Google Antigravity

- **Antigravity Python SDK**: point `LocalOpenAIAgentConfig` at `http://127.0.0.1:8080/v1` with the model ID from
  `GET /v1/models`.
- **Antigravity IDE**: the built-in IDE UI does not natively expose an arbitrary OpenAI-compatible endpoint setting;
  connecting a local server requires an external translation proxy.
