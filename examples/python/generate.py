"""Runtime level in Python: load a ternary GGUF model, ask it a question and stream the answer to the terminal.

    python generate.py model.gguf ["question"]
"""

import sys

import quintrit


def main() -> int:
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} model.gguf [\"question\"]", file=sys.stderr)
        return 2

    question = sys.argv[2] if len(sys.argv) > 2 else "What is ternary computing?"

    try:
        model = quintrit.Model.load(sys.argv[1])
        print(f"{model.architecture} model, {model.n_layers} layers, {model.kernel} kernel")

        # The question in the chat format of the model. The other formats end an answer with the model's end-of-sequence
        # token; the "llama" format goes on to the next turn, which starts with "###".
        prompt = model.format_chat([{"role": "user", "content": question}])
        stop = "###" if model.architecture == "llama" else None
        prompt_tokens = len(model.tokenizer.encode(prompt))

        # Stream generated tokens
        stream = model.stream(prompt, max_tokens=64, stop=stop)
        for piece in stream:
            print(piece, end="", flush=True)

        print(f"\n[{prompt_tokens} prompt tokens, {stream.n_tokens} generated]")
        return 0
    except quintrit.QuintritError as e:
        print(f"quintrit error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
