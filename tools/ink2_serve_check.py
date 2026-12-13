"""Check prompt reuse and SSE against cold greedy runs on a local Inkling server.

Start --inkling2-serve with --ctx 2048 or larger. Run without competing clients.
"""

import argparse
import json
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--wrap", action="store_true", help="exercise sliding-window eviction")
    args = parser.parse_args()

    def request(messages, stream=False, limit=12):
        body = json.dumps(dict(model="inkling-2-mini", messages=messages,
                               stream=stream, max_tokens=limit, reasoning_effort="none"))
        start = time.perf_counter()
        req = urllib.request.Request(args.url + "/v1/chat/completions", body.encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as response:
            if stream:
                chunks = [line[6:].strip() for line in response if line.startswith(b"data: ")]
                assert chunks[-1] == b"[DONE]"
                choices = [json.loads(c)["choices"][0] for c in chunks[:-1]]
                assert choices[-1]["finish_reason"] in ("stop", "length")
                return "".join(c["delta"].get("content", "") for c in choices)
            result = json.load(response)
        usage = result["usage"]
        if limit == 96:
            assert usage["completion_tokens"] > 65, "generation stopped before ring eviction"
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print(f'{usage["prompt_tokens"]} prompt, {cached} cached, '
              f'{usage["completion_tokens"]} generated: {time.perf_counter() - start:.3f}s')
        return result["choices"][0]["message"], usage["prompt_tokens"], cached

    def user(text):
        return {"role": "user", "content": text}

    repeats = 95 if args.wrap else 62
    task = "Count from 1 to 200, one number per line." if args.wrap else "What animal jumps?"
    prompt = [user("The quick brown fox jumps over the lazy dog. " * repeats + task)]
    first, size, _ = request(prompt, limit=96 if args.wrap else 12)
    assert size > 512
    if args.wrap:
        assert size > 1088
    repeat, _, cached = request(prompt, limit=96 if args.wrap else 12)
    assert cached == size and repeat == first
    assert request(prompt, stream=True, limit=96 if args.wrap else 12) == first["content"]
    follow = prompt + [{"role": "assistant", "content": first["content"]}, user("Over what?")]
    warm, _, cached = request(follow)
    assert cached == size
    request([user("Hello")], limit=1)
    cold, _, cached = request(follow)
    assert cached == 0 and cold == warm

    # Replay the full assistant turn (including any reasoning). The final
    # sampled token at the length limit has not been fed to the model yet.
    prompt = [user("List the numbers from 1 to 100 in ascending order separated by commas.")]
    assistant, size, _ = request(prompt, limit=160)
    follow = prompt + [assistant, user("Which is the first number?")]
    warm, _, cached = request(follow)
    assert cached == size + 159, "expected the live KV and conv state after 159 forwards"
    request([user("Reset")], limit=1)
    cold, _, cached = request(follow)
    assert cached == 0 and cold == warm

    # A changed answer still shares the prompt, but must not inherit any
    # decode state from the original answer.
    request(prompt)
    edited = prompt + [{"role": "assistant", "content": "42."}, user("Repeat that.")]
    warm, _, cached = request(edited)
    assert cached == size
    request([user("Reset")], limit=1)
    cold, _, cached = request(edited)
    assert cached == 0 and cold == warm


if __name__ == "__main__":
    main()
