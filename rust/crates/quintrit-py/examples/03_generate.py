"""Runtime level: load a ternary GGUF model, tokenize, generate and stream text.

    python examples/03_generate.py path/to/ggml-model-i2_s.gguf ["question"]
"""

import sys

import quintrit

if len(sys.argv) < 2:
    sys.exit(__doc__)

model = quintrit.Model.load(sys.argv[1])  # threads / kernel are chosen automatically
print(model)

tokenizer = model.tokenizer
question = sys.argv[2] if len(sys.argv) > 2 else "What is ternary computing?"
# Every model family has its own chat format. The "llama" format goes on to the next turn, which starts with "###";
# the other formats end an answer with the model's end-of-sequence token.
prompt = model.format_chat([{"role": "user", "content": question}])
end_of_answer = ["###"] if model.architecture == "llama" else []
ids = tokenizer.encode(question)  # the tokenizer turns text into token ids and back
print(f"{len(ids)} tokens in the question; round trip ok: {tokenizer.decode(ids) == question}")

# Greedy decoding is deterministic.
print(model.generate(prompt, max_tokens=48, stop=end_of_answer))

# Streaming: an iterator over text pieces; Ctrl-C interrupts it.
print("--- streaming ---")
stream = model.stream(prompt, max_tokens=48, temperature=0.8, top_k=40, top_p=0.9, seed=1, stop=end_of_answer)
for piece in stream:
    print(piece, end="", flush=True)
print(f"\n[{stream.n_tokens} tokens, finished: {stream.finish_reason}]")

# Stop sequences end the text before the first match.
print("--- stop sequence ---")
print(model.generate(prompt, max_tokens=200, stop=end_of_answer + ["\n\n"]))
