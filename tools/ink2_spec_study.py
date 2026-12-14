"""Compare an external llama-server's Inkling drafters using LoopSpec framing."""

import argparse
import hashlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


def run(args, variant, baselines):
    kind, depth = variant.split(":")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(args.ctx), "-np", "1", "--fit", "off", "--no-warmup", "--metrics"]
    if kind != "plain":
        draft = getattr(args, kind)
        if not draft:
            raise ValueError(f"Supply --{kind} PATH")
        cmd += ["-md", draft, "--spec-type", "draft-" + ("dspark" if kind == "old" else kind),
                "--spec-draft-n-max", depth]

    def api(path, data=None):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}",
                                     data=None if data is None else json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=150) as res:
            return json.load(res)

    def tokens(text):
        return api("tokenize", {"content": text, "add_special": False})["tokens"]

    with (args.logs / f"{variant.replace(':', '-')}.log").open("a") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=log)
        try:
            for _ in range(400):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server failed; see {log.name}")
                try:
                    api("health")
                    break
                except urllib.error.URLError:
                    time.sleep(0.2)
            else:
                raise TimeoutError("Server did not become ready")
            prefix = [200002, 200004] + tokens("Thinking effort level: 0") + [200010, 200000, 200004]
            code = tokens((Path(__file__).resolve().parents[1] / "benchmarks/ink2_new_code.txt").read_text())
            prose = tokens("Explain why the sky is blue to a curious child. Use examples from everyday life in three paragraphs.")
            padding = tokens("This is background information about an unrelated project. " * 160)
            cases = {"code": code, "prose": prose, "long": padding[:960] + code}
            for name in args.cases:
                ids = prefix + cases[name] + [200010, 200001, 200004]
                if len(ids) + args.tokens > args.ctx:
                    raise ValueError(f"{name} exceeds context; increase --ctx")
                for index, count in enumerate([12] + [args.tokens] * args.runs):
                    out = api("completion", {"prompt": ids, "temperature": 0, "seed": 1,
                              "n_predict": count, "cache_prompt": False,
                              "return_tokens": True, "stream": False})
                    if index == 0:
                        continue
                    t = out["timings"]
                    digest = hashlib.sha256(out["content"].encode()).hexdigest()
                    if kind == "plain":
                        baselines.setdefault(name, digest)
                    print(json.dumps(dict(variant=variant, case=name, prompt=len(ids),
                          generated=t["predicted_n"], tok_s=round(t["predicted_per_second"], 3),
                          accepted=t.get("draft_n_accepted"), proposed=t.get("draft_n"),
                          text_sha256=digest, matches_plain=digest == baselines[name]
                          if name in baselines else None)), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--model", required=True)
    for kind in ("dspark", "old", "dflash2"):
        parser.add_argument("--" + kind)
    parser.add_argument("--variants", nargs="+", default=["plain:0", "dspark:3", "dflash2:7"])
    parser.add_argument("--cases", nargs="+", choices=["code", "prose", "long"],
                        default=["code", "prose", "long"])
    parser.add_argument("--ctx", type=int, default=1536)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--logs", type=Path, required=True)
    args = parser.parse_args()
    args.logs.mkdir(exist_ok=True, parents=True)
    references = {}
    for variant in args.variants:
        run(args, variant, references)
