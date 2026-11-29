# Examples for the HTTP server

Both examples talk to a running [`quintrit-server`](../../docs/guides/server.md). Start the program of a release
archive (or the one `cargo install quintrit-server` builds) with any supported model:

```bash
quintrit-server --model path/to/model.gguf
```

Or run it from the sources, in [`rust/`](../../rust/):

```bash
cargo run --release -p quintrit-server -- --model path/to/model.gguf
```

They use the server at `http://127.0.0.1:8080` without an API key; set `QUINTRIT_URL` and `QUINTRIT_API_KEY` to change
that.

## curl

[`requests.sh`](requests.sh) (Bash and curl) asks for the health and the model, then makes a chat completion, a streaming
chat completion and a text completion, and prints the raw responses:

```bash
bash requests.sh
```

## Python

[`client.py`](client.py) uses the official OpenAI package (Python 3.9 or newer): it holds a conversation of two turns,
one streamed, and prints the token counts, among them the prompt tokens that came from the KV cache.

```bash
python -m pip install openai
python client.py
```
