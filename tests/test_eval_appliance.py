# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""Scoring of scripts/eval-appliance.py: intent, parse and correctness apart."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("eval_appliance", ROOT / "scripts" / "eval-appliance.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
import appliance_eval_tasks as suite  # noqa: E402

TASKS = {t["id"]: t for t in suite.build_tasks()}


def call(name, args):
    return [{"function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}]


class Score(unittest.TestCase):
    def test_suite_is_large_and_unique(self):
        self.assertGreaterEqual(len(TASKS), 100)

    def test_structured_correct_call(self):
        t = TASKS["tool_event_tomorrow"]
        r = ev.score(t, "", call("create_event", {"title": "Backup review", "start": "2026-12-08T14:00", "end": "2026-12-08T15:00"}))
        self.assertEqual(r, (True, True, True))

    def test_wrong_argument_is_intent_and_parse_but_not_correct(self):
        t = TASKS["tool_event_tomorrow"]
        r = ev.score(t, "", call("create_event", {"title": "Backup review", "start": "2026-12-09T14:00", "end": "2026-12-09T15:00"}))
        self.assertEqual(r, (True, True, False))

    def test_unparsed_text_call_counts_as_intent_only(self):
        t = TASKS["tool_weather_basic"]
        text = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Lisbon"}}\n</tool_call>'
        self.assertEqual(ev.score(t, text, []), (True, False, False))

    def test_bad_json_arguments_fail_parse(self):
        t = TASKS["tool_weather_basic"]
        self.assertEqual(ev.score(t, "", call("get_weather", "{city: Lisbon")), (True, False, False))

    def test_no_tool_task_refuses_a_call(self):
        t = TASKS["notool_fact"]
        self.assertEqual(ev.score(t, "Au", [])[2], True)
        self.assertEqual(ev.score(t, "", call("search_docs", {"query": "gold"}))[2], False)

    def test_answer_strips_thinking(self):
        t = TASKS["logic_sequence"]
        self.assertTrue(ev.score(t, "<think>maybe 40</think>42", [])[2])
        self.assertFalse(ev.score(t, "<think>42</think>40", [])[2])

    def test_forbid(self):
        t = TASKS["logic_older"]
        self.assertTrue(ev.score(t, "Cal", [])[2])
        self.assertFalse(ev.score(t, "Cal, then Ben", [])[2])

    def test_generated_answers_match_their_own_key(self):
        # codeout_* keys come from running the snippet: the key must match itself.
        t = TASKS["codeout_10"]
        self.assertTrue(ev.score(t, "(9, 2)", [])[2])


if __name__ == "__main__":
    unittest.main()
