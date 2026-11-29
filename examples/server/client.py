"""A conversation with a running quintrit-server through the official OpenAI package.

python -m pip install openai
python client.py
"""

import os

from openai import OpenAI

base_url = os.environ.get("QUINTRIT_URL", "http://127.0.0.1:8080") + "/v1"
# The package insists on a key; a server without one ignores it.
client = OpenAI(base_url=base_url, api_key=os.environ.get("QUINTRIT_API_KEY", "none"))

model = client.models.list().data[0].id
print(f"Model: {model}")

messages = [
    {"role": "system", "content": "You are a helpful assistant. Answer briefly."},
    {"role": "user", "content": "What is ternary computing?"},
]

# 1. A whole answer.
answer = client.chat.completions.create(model=model, messages=messages, max_tokens=64, temperature=0)
choice = answer.choices[0]
print(f"\nUser: {messages[-1]['content']}\nAssistant: {choice.message.content}")
usage = answer.usage
print(f"[{choice.finish_reason}; {usage.prompt_tokens} prompt and {usage.completion_tokens} answer tokens]")

# 2. The next turn, streamed. The server reuses its KV cache for the part of the prompt it has already seen.
messages += [
    {"role": "assistant", "content": choice.message.content},
    {"role": "user", "content": "Which digits does the balanced form use?"},
]
print(f"\nUser: {messages[-1]['content']}\nAssistant: ", end="")
stream = client.chat.completions.create(
    model=model,
    messages=messages,
    max_tokens=64,
    temperature=0,
    stream=True,
    stream_options={"include_usage": True},
)
for chunk in stream:
    # The last chunk carries the token counts and no choice.
    if chunk.choices:
        piece = chunk.choices[0].delta.content
        if piece:
            print(piece, end="", flush=True)
        finish_reason = chunk.choices[0].finish_reason or ""
        if finish_reason:
            print(f"\n[{finish_reason}", end="")
    elif chunk.usage:
        cached = chunk.usage.prompt_tokens_details.cached_tokens
        print(f"; {chunk.usage.prompt_tokens} prompt tokens, {cached} of them from the KV cache]")
