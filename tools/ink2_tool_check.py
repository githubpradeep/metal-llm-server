"""Exercise Inkling's OpenAI tool round trip on a running server (stdlib only)."""
import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    url = parser.parse_args().url + "/v1/chat/completions"
    weather = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]},
        },
    }
    messages = [{"role": "user", "content": "What is the current weather in Paris? Use the weather tool."}]

    def chat(**kwargs):
        body = dict(model="inkling-2-mini", messages=messages, tools=[weather],
                    max_tokens=256, reasoning_effort="none")
        body.update(kwargs)
        req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return urlopen(req, timeout=90)

    def check_call(call):
        assert call["type"] == "function" and call["id"]
        assert call["function"]["name"] == "get_weather"
        assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}

    with chat() as response:
        choice = json.load(response)["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assistant = choice["message"]
    assert assistant["content"] is None
    call, = assistant["tool_calls"]
    check_call(call)
    print("auto: OK")

    with chat(stream=True, parallel_tool_calls=False,
              tool_choice={"type": "function", "function": {"name": "get_weather"}}) as response:
        events = [line[6:].strip() for line in response if line.startswith(b"data: ")]
    assert events[-1] == b"[DONE]"
    choices = [json.loads(event)["choices"][0] for event in events[:-1]]
    assert choices[-1]["finish_reason"] == "tool_calls"
    streamed, = [tc for c in choices for tc in c["delta"].get("tool_calls", [])]
    assert streamed["index"] == 0 and streamed["id"] != call["id"]
    check_call(streamed)
    print("named streaming call: OK")

    messages.extend([assistant, {"role": "tool", "tool_call_id": call["id"],
                                 "content": '{"temperature_celsius":17,"condition":"sunny"}'}])
    with chat() as response:
        answer = json.load(response)["choices"][0]
    assert answer["finish_reason"] == "stop" and "17" in answer["message"]["content"]
    print("tool result: OK")

    messages[-1]["tool_call_id"] = "call_unknown"
    try:
        chat()
    except HTTPError as err:
        assert err.code == 400
    else:
        raise AssertionError("Unknown tool call ID accepted")
    print("invalid tool result rejected: OK")


if __name__ == "__main__":
    main()
