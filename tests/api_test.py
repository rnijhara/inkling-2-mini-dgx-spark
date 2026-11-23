"""API smoke tests for the Inkling 2 Mini SGLang endpoint (stdlib only).

Usage:
  python3 -I tests/api_test.py [http://HOST:PORT/v1]
  INKLING_BASE_URL=http://HOST:PORT python3 -I tests/api_test.py
"""
import json, os, sys, time, urllib.request, base64, struct, zlib

BASE = (
    sys.argv[1].rstrip("/")
    if len(sys.argv) > 1
    else os.environ.get("INKLING_BASE_URL", "http://127.0.0.1:8000").rstrip("/") + "/v1"
)
MODEL = "inkling-2-mini"


def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.load(r)
    return r


def chat(messages, **kw):
    t = time.time()
    d = post("/chat/completions", {"model": MODEL, "messages": messages, **kw})
    return d, time.time() - t


results = []
def check(name, ok, detail=""):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

# 1. models
m = json.load(urllib.request.urlopen(BASE + "/models"))
check("models list", any(x["id"] == MODEL for x in m["data"]), json.dumps(m["data"])[:200])

# 2. basic chat + reasoning separated
d, dt = chat([{"role": "user", "content": "What is 17*23? Answer with just the number."}], max_tokens=2048)
msg = d["choices"][0]["message"]
u = d["usage"]
check("basic chat", "391" in (msg.get("content") or ""),
      f"content={msg.get('content')!r} reasoning_len={len(msg.get('reasoning_content') or '')} "
      f"tokens={u['completion_tokens']} {dt:.1f}s ({u['completion_tokens']/dt:.1f} tok/s)")
check("reasoning separated", bool(msg.get("reasoning_content")) and "<|" not in (msg.get("content") or ""))

# 3. reasoning effort: compare reasoning length low vs high
lens = {}
for eff in ["low", "high"]:
    for how, extra in [("top", {"reasoning_effort": eff}),
                       ("kwargs", {"chat_template_kwargs": {"reasoning_effort": eff}})]:
        try:
            d, dt = chat([{"role": "user", "content": "How many r's are in 'strawberry raspberry'?"}],
                         max_tokens=4096, **extra)
            lens[(eff, how)] = d["usage"]["completion_tokens"]
        except Exception as e:
            lens[(eff, how)] = f"ERR {e}"
print("reasoning-effort completion tokens:", lens)

# 4. tool calling
tools = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file from the workspace",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
    "name": "bash", "description": "Run a shell command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
msgs = [{"role": "system", "content": "You are a coding agent. Use tools to inspect the workspace."},
        {"role": "user", "content": "Use read_file to open src/main.py and tell me what it does."}]
d, dt = chat(msgs, tools=tools, tool_choice="auto", max_tokens=4096)
msg = d["choices"][0]["message"]
tc = msg.get("tool_calls") or []
ok = bool(tc) and tc[0]["function"]["name"] == "read_file" and \
    json.loads(tc[0]["function"]["arguments"]).get("path", "").endswith("main.py")
check("tool call emitted", ok, f"finish={d['choices'][0]['finish_reason']} calls={json.dumps(tc)[:300]}")

# 5. multi-turn tool result round trip
if tc:
    msgs += [{"role": "assistant", "content": msg.get("content"), "tool_calls": tc},
             {"role": "tool", "tool_call_id": tc[0]["id"],
              "content": "def add(a, b):\n    return a + b\n\nif __name__ == '__main__':\n    print(add(2, 3))\n"}]
    d, dt = chat(msgs, tools=tools, max_tokens=4096)
    c = d["choices"][0]["message"].get("content") or ""
    check("tool result round trip", "add" in c.lower(), f"content={c[:200]!r}")

# 6. parallel / multiple tool calls
d, dt = chat([{"role": "user", "content": "Read both README.md and setup.py at the same time."}],
             tools=tools, max_tokens=4096)
tc = d["choices"][0]["message"].get("tool_calls") or []
check("multiple tool calls", len(tc) >= 2, f"n={len(tc)} {[c['function']['arguments'] for c in tc]}")

# 7. streaming with tools (what opencode uses)
r = post("/chat/completions", {"model": MODEL, "messages": msgs[:2], "tools": tools, "stream": True,
                               "max_tokens": 4096, "stream_options": {"include_usage": True}}, stream=True)
saw_reason = saw_tool = saw_usage = False; finish = None; args = ""
for line in r:
    line = line.decode().strip()
    if not line.startswith("data: ") or line == "data: [DONE]":
        continue
    ch = json.loads(line[6:])
    if ch.get("usage"): saw_usage = True
    for c in ch.get("choices", []):
        dl = c.get("delta", {})
        if dl.get("reasoning_content"): saw_reason = True
        for t in dl.get("tool_calls") or []:
            saw_tool = True; args += t.get("function", {}).get("arguments") or ""
        finish = c.get("finish_reason") or finish
check("streaming tool call", saw_tool and finish == "tool_calls",
      f"reasoning={saw_reason} usage={saw_usage} finish={finish} args={args!r}")

# 8. vision: tiny generated PNG (solid red 64x64)
def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
img = base64.b64encode(png(64, 64, (220, 20, 20))).decode()
d, dt = chat([{"role": "user", "content": [
    {"type": "text", "text": "What single color fills this image? One word."},
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}}]}], max_tokens=2048)
c = d["choices"][0]["message"].get("content") or ""
check("vision", "red" in c.lower(), f"content={c!r}")

print(f"\n{sum(ok for _, ok in results)}/{len(results)} passed")
