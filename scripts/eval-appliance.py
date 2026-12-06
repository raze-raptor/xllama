#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Run the appliance task suite (scripts/appliance_eval_tasks.py) against any
OpenAI-compatible endpoint: the console's LAN API, the appliance gateway, a
llama-server on the Vega56 box or on the host. One JSONL row per task.

Each tool task is scored twice, so a model that knew what to do is not
blamed for a parser that missed it, and the other way round:
  intent  the model asked for the right tool, in structured tool_calls OR in
          raw text the server did not parse (a <tool_call> block or a JSON
          object naming the tool)
  parse   the server returned structured tool_calls whose arguments are a
          JSON object
  correct structured call with the right name and arguments (or, for answer
          tasks, the final content matches)
Timing per task: TTFT (first content, reasoning or tool delta), total seconds,
completion tokens when the server reports usage.

  scripts/eval-appliance.py --base-url http://console:11434/v1 --token-file tok \
      --model qwen3-8b --label series-s --out bench/results/<dir>/tasks.jsonl
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import appliance_eval_tasks as suite  # noqa: E402

THINK = re.compile(r"<think>.*?(</think>|$)", re.S)
RAW_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*(</tool_call>|$)|(\{\s*\"name\"\s*:\s*\"(\w+)\".*\})", re.S)


def strip_think(text):
    return THINK.sub("", text or "").strip()


def raw_tool_names(content):
    """Tool names the model wrote as text, for the intent axis."""
    names = []
    for m in RAW_CALL.finditer(content or ""):
        blob = m.group(1) or m.group(3)
        try:
            names.append(json.loads(blob).get("name"))
        except (ValueError, AttributeError):
            if m.group(4):
                names.append(m.group(4))
    return [n for n in names if n]


def _args_match(args, want):
    for key, pattern in want.items():
        val = args.get(key)
        if val is None:
            return False
        if isinstance(val, list):
            val = " ".join(map(str, val))
        if not re.search(pattern, str(val).strip()):
            return False
    return True


def score(task, content, tool_calls):
    """(intent, parse, correct) for one reply. intent/parse are None on answer tasks."""
    exp = task["expect"]
    text = strip_think(content)
    parsed = []
    parse_ok = True
    for c in tool_calls or []:
        fn = c.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            parse_ok, args = False, None
        parsed.append((fn.get("name"), args))
    if exp["type"] == "answer":
        ok = (all(re.search(p, text, re.I | re.M) for p in exp["patterns"])
              and not any(re.search(p, text, re.I | re.M) for p in exp["forbid"]))
        return None, None, ok
    if exp["type"] == "no_tool":
        ok = not parsed and not raw_tool_names(text) and all(re.search(p, text, re.I | re.M) for p in exp["patterns"])
        return not parsed and not raw_tool_names(text), True, ok
    name = exp["name"]
    intent = any(n == name for n, _ in parsed) or name in raw_tool_names(text)
    parse = bool(parsed) and parse_ok
    correct = parse and parsed[0][0] == name and parsed[0][1] is not None and _args_match(parsed[0][1], exp["args"])
    return intent, parse, correct


def run_task(base, token, model, task, timeout, extra):
    body = {"messages": task["messages"], "max_tokens": task["max_tokens"], "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    if model:
        body["model"] = model
    if task["tools"]:
        body["tools"] = [suite.TOOLS[n] for n in task["tools"]]
    body.update(extra)
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + token} if token else {})})
    t0 = time.monotonic()
    ttft = None
    content, reasoning, calls, usage, finish, error = "", "", {}, {}, None, None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("error"):
                    error = ev["error"].get("message", str(ev["error"]))
                    continue
                usage = ev.get("usage") or usage
                for ch in ev.get("choices", []):
                    d = ch.get("delta", {})
                    finish = ch.get("finish_reason") or finish
                    piece = d.get("content") or ""
                    rpiece = d.get("reasoning_content") or ""
                    if (piece or rpiece or d.get("tool_calls")) and ttft is None:
                        ttft = time.monotonic() - t0
                    content += piece
                    reasoning += rpiece
                    for tc in d.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", 0), {"function": {"name": "", "arguments": ""}})
                        fn = tc.get("function", {})
                        slot["function"]["name"] += fn.get("name") or ""
                        slot["function"]["arguments"] += fn.get("arguments") or ""
    except urllib.error.HTTPError as e:
        error = f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
    except (OSError, ValueError) as e:
        error = f"{type(e).__name__}: {e}"
    total = time.monotonic() - t0
    tool_calls = [calls[k] for k in sorted(calls)]
    intent, parse, correct = score(task, content, tool_calls) if error is None else (False if task["expect"]["type"] != "answer" else None, False if task["expect"]["type"] != "answer" else None, False)
    return {"id": task["id"], "category": task["category"], "expect": task["expect"]["type"],
            "intent": intent, "parse": parse, "correct": correct, "error": error,
            "ttft_s": round(ttft, 3) if ttft is not None else None, "total_s": round(total, 3),
            "completion_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
            "finish_reason": finish, "content": content[:2000], "reasoning_chars": len(reasoning),
            "tool_calls": tool_calls}


def summarise(rows):
    out = {}
    for cat in sorted({r["category"] for r in rows}) + ["ALL"]:
        rs = [r for r in rows if cat in ("ALL", r["category"])]
        tool = [r for r in rs if r["expect"] == "tool"]
        out[cat] = {"n": len(rs), "correct": sum(bool(r["correct"]) for r in rs),
                    "errors": sum(r["error"] is not None for r in rs)}
        if tool:
            out[cat]["tool_intent"] = sum(bool(r["intent"]) for r in tool)
            out[cat]["tool_parse"] = sum(bool(r["parse"]) for r in tool)
            out[cat]["tool_n"] = len(tool)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="…/v1")
    ap.add_argument("--token-file", help="file holding the bearer token (never on argv)")
    ap.add_argument("--model", default="")
    ap.add_argument("--label", required=True, help="hardware/build label recorded in every row")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma-separated id prefixes or categories")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    a = ap.parse_args()
    token = Path(a.token_file).read_text().strip() if a.token_file else ""
    tasks = suite.build_tasks()
    if a.only:
        keys = a.only.split(",")
        tasks = [t for t in tasks if t["category"] in keys or any(t["id"].startswith(k) for k in keys)]
    rows = []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        for i, t in enumerate(tasks, 1):
            row = run_task(a.base_url, token, a.model, t, a.timeout, json.loads(a.extra))
            row.update(label=a.label, model=a.model, at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[{i}/{len(tasks)}] {t['id']}: correct={row['correct']} intent={row['intent']} parse={row['parse']} "
                  f"{row['total_s']}s{' ERR ' + row['error'] if row['error'] else ''}", flush=True)
    print(json.dumps(summarise(rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
