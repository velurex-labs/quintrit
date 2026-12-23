"""Minimal OpenAI-compatible tool-calling loop against `quintrit-server`.

Run a tool-capable model first (for example a Qwen3, Qwen3.5, or Nemotron-H GGUF):
    quintrit-server --model path/to/model.gguf

Then run:
    python examples/server/tools.py
"""

import json
import sys
import urllib.request

BASE_URL = "http://127.0.0.1:8080/v1/chat/completions"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }
]


def post(payload: dict) -> dict:
    req = urllib.request.Request(
        BASE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_tool(name: str, arguments: dict) -> str:
    if name == "get_weather":
        city = arguments.get("city", "unknown")
        unit = arguments.get("unit", "celsius")
        return json.dumps({"city": city, "temperature": 18 if unit == "celsius" else 64, "condition": "sunny"})
    return json.dumps({"error": f"unknown tool: {name}"})


def main() -> int:
    messages = [{"role": "user", "content": "What is the weather in Prague in celsius?"}]
    for _ in range(4):
        response = post({"messages": messages, "tools": TOOLS, "temperature": 0.0, "max_tokens": 512})
        choice = response["choices"][0]
        message = choice["message"]
        if message.get("reasoning_content"):
            print(f"[thinking] {message['reasoning_content']}\n")
        messages.append(message)

        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            print(message.get("content", ""))
            return 0

        for tc in tool_calls:
            fn = tc["function"]
            args = json.loads(fn["arguments"])
            print(f"[tool_call] {fn['name']}({args})")
            result = run_tool(fn["name"], args)
            print(f"[tool_result] {result}\n")
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})

    print("Reached maximum tool iterations.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
