"""Throughput / latency benchmark for the Inkling 2 Mini endpoint (stdlib only).

Measures per request via streaming: TTFT, decode tok/s (completion tokens after first token),
and aggregate throughput across N concurrent requests.

Usage:
  INKLING_BASE_URL=http://HOST:PORT python3 -I tests/bench.py single
  INKLING_BASE_URL=http://HOST:PORT python3 -I tests/bench.py conc 1,2,4,8
  INKLING_BASE_URL=http://HOST:PORT python3 -I tests/bench.py long 16000,64000
"""
import json, os, sys, time, threading, urllib.request, random, statistics as st

BASE = (
    os.environ.get("INKLING_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    + "/v1/chat/completions"
)
MODEL = "inkling-2-mini"

CODING_PROMPTS = [
    "Write a Python LRU cache class with get/put in O(1), with type hints and docstrings, plus pytest tests.",
    "Implement a TypeScript debounce and throttle utility with full JSDoc and examples.",
    "Write a Go HTTP middleware that does rate limiting per IP using a token bucket. Include tests.",
    "Write a Rust function that parses a CSV line handling quoted fields and escaped quotes, with unit tests.",
    "Write a bash script that backs up a directory to a dated tar.gz, keeps the last 7, and logs to syslog.",
    "Implement Dijkstra's algorithm in Python with a heap, and explain its complexity.",
    "Write a React hook useFetch with abort support, caching and retries, in TypeScript.",
    "Write a SQL schema for a blog (users, posts, comments, tags) and 5 useful queries with indexes.",
]


def one(messages, max_tokens, out, effort="low"):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"reasoning_effort": effort}}
    t0 = time.time(); first = None; usage = None
    req = urllib.request.Request(BASE, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])
            if ch.get("usage"):
                usage = ch["usage"]
            for c in ch.get("choices", []):
                dl = c.get("delta", {})
                if first is None and (dl.get("content") or dl.get("reasoning_content") or dl.get("tool_calls")):
                    first = time.time()
    t1 = time.time()
    n = usage["completion_tokens"]
    out.append({"ttft": first - t0, "total": t1 - t0, "ctoks": n, "ptoks": usage["prompt_tokens"],
                "decode_tps": (n - 1) / (t1 - first) if t1 > first else 0})


def run_conc(c, max_tokens=1024, effort="low"):
    out = []; ths = []
    t0 = time.time()
    for i in range(c):
        p = CODING_PROMPTS[i % len(CODING_PROMPTS)] + f" (variant {random.randint(0, 10**9)})"
        th = threading.Thread(target=one, args=([{"role": "user", "content": p}], max_tokens, out, effort))
        th.start(); ths.append(th)
    for th in ths: th.join()
    wall = time.time() - t0
    tot = sum(o["ctoks"] for o in out)
    print(f"c={c:>2}  aggregate {tot / wall:7.1f} tok/s | per-req decode mean {st.mean(o['decode_tps'] for o in out):5.1f} "
          f"min {min(o['decode_tps'] for o in out):5.1f} tok/s | TTFT mean {st.mean(o['ttft'] for o in out):5.2f}s "
          f"| {tot} toks in {wall:.1f}s", flush=True)
    return out


def filler(n_tokens_approx):
    # Realistic-ish code context: repeated, numbered Python functions (unique so no prefix reuse inside).
    salt = random.randint(0, 10**9)
    chunks = []; i = 0
    while len(chunks) * 60 < n_tokens_approx:
        chunks.append(f"def handler_{salt}_{i}(req, ctx):\n    \"\"\"Handle request type {i}.\"\"\"\n"
                      f"    if req.get('kind') == {i}:\n        return ctx.dispatch('{i}', req['payload'] * {i % 7 + 1})\n"
                      f"    return None\n")
        i += 1
    return "\n".join(chunks)


def run_long(n):
    ctx = filler(n)
    msgs = [{"role": "user", "content": "Here is a module:\n```python\n" + ctx +
             "\n```\nWhich handler multiplies the payload by 7 when kind == 6? Give the function name, then "
             "write a short docstring improvement for it."}]
    out = []
    one(msgs, 512, out)
    o = out[0]
    print(f"ctx {o['ptoks']:>6} toks cold: TTFT {o['ttft']:6.2f}s (prefill {o['ptoks'] / o['ttft']:6.0f} tok/s) "
          f"decode {o['decode_tps']:5.1f} tok/s", flush=True)
    out = []
    one(msgs, 512, out)  # same prompt again -> radix prefix cache
    o = out[0]
    print(f"ctx {o['ptoks']:>6} toks warm (prefix cached): TTFT {o['ttft']:5.2f}s decode {o['decode_tps']:5.1f} tok/s",
          flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "single":
        for eff in ["low", "high"]:
            outs = []
            for i in range(3):
                outs += run_conc(1, 2048, eff)
            print(f"  -> single-stream reasoning_effort={eff}: mean decode "
                  f"{st.mean(o['decode_tps'] for o in outs):.1f} tok/s\n", flush=True)
    elif mode == "conc":
        for c in [int(x) for x in sys.argv[2].split(",")]:
            run_conc(c, 1024)
    elif mode == "long":
        for n in [int(x) for x in sys.argv[2].split(",")]:
            run_long(n)
