#!/usr/bin/env python3
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Tool-calling check against an OpenAI-compatible server (llama-server --jinja).

Scores each case on: right tool (or rightly no tool) and right arguments. Cases are
household assistant jobs, the work Bastion would do. 24 cases is small: a difference
of one or two is noise, a difference of five is not.

  tool-eval.py --url http://127.0.0.1:8080 [--no-think] [--out results.json]
  tool-eval.py --self-test
"""
import argparse
import json
import sys
import time
import urllib.request


def fn(name, desc, **props):
    req = [k for k, v in props.items() if not v.pop("optional", False)]
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": req}}}


S = {"type": "string"}
I = {"type": "integer"}
TOOLS = [
    fn("get_weather", "Current weather for a city", city=dict(S)),
    fn("set_timer", "Start a countdown timer", minutes=dict(I), label=dict(S, optional=True)),
    fn("play_music", "Play music matching a description", genre=dict(S), mood=dict(S, optional=True)),
    fn("add_calendar_event", "Add a calendar event", title=dict(S), date=dict(S, description="YYYY-MM-DD"),
       time=dict(S, description="HH:MM 24h", optional=True)),
    fn("search_notes", "Search the user's saved notes", query=dict(S)),
    fn("control_light", "Turn a room's lights on or off or set brightness", room=dict(S),
       state=dict(S, enum=["on", "off"]), brightness=dict(I, description="0-100", optional=True)),
    fn("send_message", "Send a text message to a contact", contact=dict(S), text=dict(S)),
    fn("convert_currency", "Convert an amount between currencies", amount={"type": "number"},
       src=dict(S, description="ISO code"), dst=dict(S, description="ISO code")),
]

# (prompt, expected tool or None, {arg: expected}). String args match case-insensitively
# by containment, so "London" passes for "London, UK".
CASES = [
    ("What's the weather like in Leeds right now?", "get_weather", {"city": "leeds"}),
    ("Is it raining in Glasgow?", "get_weather", {"city": "glasgow"}),
    ("Set a timer for 12 minutes for the pasta.", "set_timer", {"minutes": 12}),
    ("Remind me in half an hour, just a timer please.", "set_timer", {"minutes": 30}),
    ("Put on some calm jazz.", "play_music", {"genre": "jazz"}),
    ("I need something upbeat, play some drum and bass", "play_music", {"genre": "drum and bass"}),
    ("Add dentist appointment on 2026-12-15 at 09:30 to my calendar", "add_calendar_event",
     {"title": "dentist", "date": "2026-12-15", "time": "09:30"}),
    ("Put 'Mum's birthday' in the calendar for 2027-03-02", "add_calendar_event",
     {"title": "birthday", "date": "2027-03-02"}),
    ("Find my notes about the boiler service", "search_notes", {"query": "boiler"}),
    ("Did I write anything down about the car insurance?", "search_notes", {"query": "insurance"}),
    ("Turn off the kitchen lights", "control_light", {"room": "kitchen", "state": "off"}),
    ("Dim the living room lights to 30 percent", "control_light", {"room": "living room", "brightness": 30}),
    ("Text Sam that I'm running ten minutes late", "send_message", {"contact": "sam", "text": "late"}),
    ("Message Priya: dinner at 7?", "send_message", {"contact": "priya", "text": "dinner"}),
    ("How much is 250 euros in pounds?", "convert_currency", {"amount": 250, "src": "eur", "dst": "gbp"}),
    ("Convert 40 USD to JPY", "convert_currency", {"amount": 40, "src": "usd", "dst": "jpy"}),
    ("Lights on in the bedroom please", "control_light", {"room": "bedroom", "state": "on"}),
    ("Play some 80s synthpop", "play_music", {"genre": "synth"}),
    # No tool should be called.
    ("What is the capital of Portugal?", None, {}),
    ("Explain in one sentence what a heat pump does.", None, {}),
    ("Thanks, that's all for now.", None, {}),
    ("Write a two-line poem about autumn.", None, {}),
    ("What's 17 times 23?", None, {}),
    ("Who wrote Pride and Prejudice?", None, {}),
]


def args_match(got, want):
    for k, v in want.items():
        g = got.get(k)
        if isinstance(v, str):
            if not isinstance(g, str) or v.lower() not in g.lower():
                return False
        elif g is None or float(g) != float(v):
            return False
    return True


def score(resp, tool, want):
    """'ok', 'wrong_tool', 'bad_args', 'missed', 'spurious' or 'invalid_json'."""
    calls = resp.get("tool_calls") or []
    if tool is None:
        return "spurious" if calls else "ok"
    if not calls:
        return "missed"
    f = calls[0]["function"]
    if f["name"] != tool:
        return "wrong_tool"
    try:
        a = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
    except json.JSONDecodeError:
        return "invalid_json"
    return "ok" if args_match(a, want) else "bad_args"


def ask(url, prompt, no_think):
    body = {"messages": [{"role": "system", "content": "You are a home assistant. Use a tool "
                          "only when the request needs one."},
                         {"role": "user", "content": prompt}],
            "tools": TOOLS, "temperature": 0, "max_tokens": 384}
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["choices"][0]["message"]


def main(a):
    res, t0 = [], time.time()
    for prompt, tool, want in CASES:
        t = time.time()
        try:
            verdict = score(ask(a.url, prompt, a.no_think), tool, want)
        except Exception as e:  # a server error is a failed case, not a crashed run
            verdict = f"error: {e}"
        res.append({"prompt": prompt, "verdict": verdict, "seconds": round(time.time() - t, 1)})
        print(f"{verdict:12} {res[-1]['seconds']:6.1f}s  {prompt}", flush=True)
    ok = sum(r["verdict"] == "ok" for r in res)
    print(f"score {ok}/{len(res)}  total {time.time() - t0:.0f}s")
    if a.out:
        json.dump({"score": ok, "cases": len(res), "results": res}, open(a.out, "w"), indent=1)


def self_test():
    call = lambda n, ar: {"tool_calls": [{"function": {"name": n, "arguments": json.dumps(ar)}}]}
    assert score(call("get_weather", {"city": "Leeds, UK"}), "get_weather", {"city": "leeds"}) == "ok"
    assert score(call("set_timer", {"minutes": "12"}), "set_timer", {"minutes": 12}) == "ok"
    assert score(call("set_timer", {"minutes": 10}), "set_timer", {"minutes": 12}) == "bad_args"
    assert score(call("play_music", {}), "set_timer", {}) == "wrong_tool"
    assert score({"content": "hi"}, None, {}) == "ok"
    assert score({"content": "hi"}, "get_weather", {}) == "missed"
    assert score(call("get_weather", {"city": "x"}), None, {}) == "spurious"
    bad = {"tool_calls": [{"function": {"name": "set_timer", "arguments": "{oops"}}]}
    assert score(bad, "set_timer", {}) == "invalid_json"
    print("self-test ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    sys.exit(self_test() if a.self_test else main(a))
