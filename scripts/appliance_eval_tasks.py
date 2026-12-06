# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
"""The appliance task suite: tool use, sysadmin, coding, reasoning, study and
scheduling, scored by scripts/eval-appliance.py.

Every task is deterministic. Generated tasks compute their expected answer
here, in Python, so no answer key is typed by hand. Expectations:

  {"type": "answer",  "patterns": [...], "forbid": [...]}
      every pattern must match the final content (case-insensitive), no forbid may
  {"type": "tool", "name": str, "args": {key: regex}}
      the first tool call must be `name` with each listed argument matching
  {"type": "no_tool", "patterns": [...]}
      tools are offered but the reply must be plain text matching the patterns
"""

import calendar
import contextlib
import datetime as dt
import io
import random

TODAY = dt.date(2026, 12, 7)  # a Monday; the system prompt states it
SYSTEM = (f"Today is {calendar.day_name[TODAY.weekday()]} {TODAY.isoformat()}. "
          "Timezone Europe/London. Be brief.")
ONLY = " Reply with the answer only."


def _fn(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
I = {"type": "integer"}
TOOLS = {t["function"]["name"]: t for t in [
    _fn("get_weather", "Current weather for a city.", {"city": S, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"]),
    _fn("run_shell", "Run a shell command on the managed Linux server and return its output.", {"command": S}, ["command"]),
    _fn("read_file", "Read a text file on the managed server.", {"path": S}, ["path"]),
    _fn("restart_service", "Restart a systemd service on the managed server.", {"name": S}, ["name"]),
    _fn("create_event", "Create a calendar event. Times are ISO 8601 local time, YYYY-MM-DDTHH:MM.",
        {"title": S, "start": S, "end": S, "attendees": {"type": "array", "items": S}}, ["title", "start", "end"]),
    _fn("set_reminder", "Set a reminder at an ISO 8601 local time.", {"text": S, "at": S}, ["text", "at"]),
    _fn("send_message", "Send a chat message to a person.", {"to": S, "text": S}, ["to", "text"]),
    _fn("search_docs", "Search the team's documentation.", {"query": S, "k": I}, ["query"]),
    _fn("calculator", "Evaluate an arithmetic expression exactly.", {"expression": S}, ["expression"]),
    _fn("create_ticket", "Open an issue ticket.", {"title": S, "priority": {"type": "string", "enum": ["low", "medium", "high"]}}, ["title", "priority"]),
]}
ALL_TOOLS = list(TOOLS)


def _sys(user):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def _answer(tid, cat, user, patterns, forbid=(), max_tokens=256):
    return {"id": tid, "category": cat, "messages": _sys(user), "tools": None,
            "expect": {"type": "answer", "patterns": list(patterns), "forbid": list(forbid)},
            "max_tokens": max_tokens}


def _tool(tid, user, name, args, tools=ALL_TOOLS, max_tokens=256):
    return {"id": tid, "category": "tool_use", "messages": _sys(user), "tools": list(tools),
            "expect": {"type": "tool", "name": name, "args": args}, "max_tokens": max_tokens}


def _num(n):
    return rf"(?<![\d.]){n}(?![\d])"


# ---- generated: arithmetic word problems -------------------------------------
def arithmetic():
    r = random.Random(1)
    out = []
    for i in range(15):
        a, b, c = r.randint(12, 89), r.randint(11, 48), r.randint(5, 99)
        kind = i % 3
        if kind == 0:
            q, ans = f"A rack holds {a} servers with {b} disks each, plus {c} spare disks. How many disks in total?", a * b + c
        elif kind == 1:
            q, ans = f"A backup job writes {a * b} GB at {b} GB per minute. How many minutes does it take?", a
        else:
            q, ans = f"You have {a * 10} requests. {c}% of them fail. How many succeed? Round down.", (a * 10 * (100 - c)) // 100
        out.append(_answer(f"arith_{i:02d}", "reasoning", q + ONLY, [_num(ans)]))
    return out


# ---- generated: dates and scheduling ----------------------------------------
def scheduling():
    r = random.Random(2)
    out = []
    for i in range(8):
        d = TODAY + dt.timedelta(days=r.randint(20, 900))
        out.append(_answer(f"weekday_{i}", "scheduling", f"What day of the week is {d.isoformat()}?" + ONLY,
                           [calendar.day_name[d.weekday()]], forbid=[w for w in calendar.day_name if w != calendar.day_name[d.weekday()]]))
    for i in range(6):
        h, m = r.randint(7, 15), r.choice([0, 15, 30, 45])
        dh, dm = r.randint(1, 3), r.choice([10, 25, 40, 50])
        end = dt.datetime(2026, 1, 1, h, m) + dt.timedelta(hours=dh, minutes=dm)
        out.append(_answer(f"endtime_{i}", "scheduling",
                           f"A meeting starts at {h:02d}:{m:02d} and lasts {dh} h {dm} min. When does it end? Use 24-hour HH:MM." + ONLY,
                           [rf"\b{end:%H:%M}\b"]))
    for i in range(6):
        a = TODAY + dt.timedelta(days=r.randint(1, 60))
        b = a + dt.timedelta(days=r.randint(3, 200))
        out.append(_answer(f"daysbetween_{i}", "scheduling",
                           f"How many days are there from {a.isoformat()} to {b.isoformat()}? Count the end day but not the start day." + ONLY,
                           [_num((b - a).days)]))
    return out


# ---- generated: what does this code print -----------------------------------
SNIPPETS = [
    "xs = [3, 1, 4, 1, 5, 9, 2, 6]\nprint(sorted(set(xs))[-3])",
    "print(sum(i * i for i in range(1, 11)))",
    "s = 'appliance'\nprint(s[::-1][:4])",
    "d = {'a': 1}\nd.setdefault('b', 2)\nd['a'] += 5\nprint(d['a'] + d['b'])",
    "print(len([x for x in range(100) if x % 7 == 0]))",
    "def f(n):\n    return 1 if n < 2 else n * f(n - 1)\nprint(f(6))",
    "x = [1, 2, 3]\ny = x\ny.append(4)\nprint(len(x))",
    "print(int('ff', 16) + 0b101)",
    "print('-'.join(w[0] for w in 'red green blue'.split()))",
    "a, b = 0, 1\nfor _ in range(10):\n    a, b = b, a + b\nprint(a)",
    "print(divmod(47, 5))",
    "print(max(['kiwi', 'fig', 'banana', 'plum'], key=len))",
    "import math\nprint(math.gcd(84, 126))",
    "print(round(7 / 2) + round(5 / 2))",
    "nums = [5, 3, 8]\nnums.sort(reverse=True)\nprint(nums[1] * 10)",
]


def code_output():
    out = []
    for i, src in enumerate(SNIPPETS):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(src, {})  # our own fixed snippets, not model output
        val = buf.getvalue().strip()
        out.append(_answer(f"codeout_{i:02d}", "coding",
                           f"What does this Python 3 program print?\n\n{src}\n" + ONLY,
                           [r"(?<![\w(,])" + "".join("\\" + c if c in "().[]{}+*?^$|\\" else c for c in val) + r"(?![\w,])"]))
    return out


# ---- hand-written: tool calls ------------------------------------------------
def tool_use():
    t = [
        _tool("tool_weather_basic", "What's the weather in Lisbon right now?", "get_weather", {"city": r"(?i)^lisbon"}),
        _tool("tool_weather_unit", "Weather in Chicago in Fahrenheit please.", "get_weather", {"city": r"(?i)chicago", "unit": r"^f$"}),
        _tool("tool_disk_usage", "Check how full the disks are on the server.", "run_shell", {"command": r"\bdf\b"}),
        _tool("tool_listening_ports", "Show me which TCP ports are listening on the server.", "run_shell", {"command": r"\b(ss|netstat|lsof)\b"}),
        _tool("tool_memory", "How much free memory does the server have?", "run_shell", {"command": r"\b(free|vmstat|/proc/meminfo)\b"}),
        _tool("tool_nginx_logs", "Show the last 50 lines of the nginx error log at /var/log/nginx/error.log.", "run_shell",
              {"command": r"tail\b.*50.*/var/log/nginx/error\.log|tail\b.*/var/log/nginx/error\.log.*50"}),
        _tool("tool_read_fstab", "Open /etc/fstab and show it to me.", "read_file", {"path": r"^/etc/fstab$"}),
        _tool("tool_restart_nginx", "nginx is wedged. Restart it.", "restart_service", {"name": r"^nginx(\.service)?$"}),
        _tool("tool_restart_pg", "Please restart the postgresql service.", "restart_service", {"name": r"^postgresql(@?[\w.-]*)?(\.service)?$"}),
        _tool("tool_event_tomorrow", "Book 'Backup review' tomorrow from 14:00 to 15:00.", "create_event",
              {"title": r"(?i)backup review", "start": r"^2026-12-08T14:00", "end": r"^2026-12-08T15:00"}),
        _tool("tool_event_friday", "Put a 30 minute 'Patch window' on Friday at 22:00.", "create_event",
              {"title": r"(?i)patch window", "start": r"^2026-12-11T22:00", "end": r"^2026-12-11T22:30"}),
        _tool("tool_event_attendees", "Schedule 'Sprint planning' next Monday 10:00-11:30 with alice and bob.", "create_event",
              {"title": r"(?i)sprint planning", "start": r"^2026-12-14T10:00", "end": r"^2026-12-14T11:30", "attendees": r"(?i)alice.*bob|bob.*alice"}),
        _tool("tool_reminder", "Remind me at 17:30 today to rotate the logs.", "set_reminder",
              {"text": r"(?i)rotat\w* .*logs?|logs?", "at": r"^2026-12-07T17:30"}),
        _tool("tool_reminder_rel", "Remind me on 2026-12-24 at 09:00 to renew the certificate.", "set_reminder",
              {"text": r"(?i)certificate", "at": r"^2026-12-24T09:00"}),
        _tool("tool_message", "Tell Priya the deploy is done.", "send_message", {"to": r"(?i)priya", "text": r"(?i)deploy"}),
        _tool("tool_search_docs", "Find our runbook about restoring the database from backup.", "search_docs",
              {"query": r"(?i)(restor|backup)"}),
        _tool("tool_search_k", "Search the docs for 'wireguard' and give me the top 3 hits.", "search_docs",
              {"query": r"(?i)wireguard", "k": r"^3$"}),
        _tool("tool_calc", "Use the calculator: 123456789 * 987654321.", "calculator", {"expression": r"123456789\s*\*\s*987654321"}),
        _tool("tool_ticket_high", "Open a high priority ticket: 'Disk on citadel at 97%'.", "create_ticket",
              {"title": r"(?i)disk.*97", "priority": r"^high$"}),
        _tool("tool_ticket_low", "File a low priority ticket to tidy the README.", "create_ticket", {"title": r"(?i)readme", "priority": r"^low$"}),
        _tool("tool_uptime", "How long has the server been up?", "run_shell", {"command": r"\buptime\b|/proc/uptime|systemctl"}),
        _tool("tool_failed_units", "Which systemd units have failed?", "run_shell", {"command": r"systemctl\b.*--failed|systemctl\b.*failed|list-units.*failed"}),
        _tool("tool_docker_ps", "List the running docker containers.", "run_shell", {"command": r"\bdocker\s+(ps|container\s+ls)\b"}),
        _tool("tool_journal", "Show the last hour of logs for the sshd unit.", "run_shell",
              {"command": r"journalctl\b.*-u\s*(sshd|ssh)\b.*(--since|-S)|journalctl\b.*(--since|-S).*-u\s*(sshd|ssh)\b"}),
        _tool("tool_subset_weather", "Is it raining in Oslo?", "get_weather", {"city": r"(?i)oslo"}, tools=["get_weather", "calculator"]),
        _tool("tool_subset_calc", "What is 2 to the power 40? Use the tool.", "calculator", {"expression": r"2\s*(\*\*|\^)\s*40|pow\(\s*2\s*,\s*40\s*\)"},
              tools=["get_weather", "calculator"]),
        _tool("tool_pick_read", "What's in /etc/hostname?", "read_file", {"path": r"^/etc/hostname$"}),
        _tool("tool_kernel", "Which kernel version is the server running?", "run_shell", {"command": r"uname\b"}),
        _tool("tool_message_multi_arg", "Send bob this exact text: 'Citadel back online at 14:05'.", "send_message",
              {"to": r"(?i)^bob$", "text": r"Citadel back online at 14:05"}),
        _tool("tool_event_duration", "Create an event 'Dentist' on 2026-12-15 at 08:15 lasting 45 minutes.", "create_event",
              {"title": r"(?i)dentist", "start": r"^2026-12-15T08:15", "end": r"^2026-12-15T09:00"}),
    ]
    return t


def _followup(tid, user, call_name, call_args, result, patterns):
    msgs = _sys(user) + [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                                              "function": {"name": call_name, "arguments": call_args}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": result},
    ]
    return {"id": tid, "category": "tool_use", "messages": msgs, "tools": ALL_TOOLS,
            "expect": {"type": "no_tool", "patterns": patterns}, "max_tokens": 256}


def tool_followups():
    return [
        _followup("follow_weather", "Weather in Rome?", "get_weather", '{"city":"Rome"}',
                  '{"temp_c": 14, "conditions": "light rain"}', [r"\b14\b", r"(?i)rain"]),
        _followup("follow_df", "How full is the root disk?", "run_shell", '{"command":"df -h /"}',
                  "Filesystem Size Used Avail Use% Mounted on\n/dev/sda1 98G 91G 7.0G 93% /", [r"\b93\s?%"]),
        _followup("follow_calc", "What is 48271 * 16807?", "calculator", '{"expression":"48271*16807"}', "811290697", [r"811,?290,?697"]),
        _followup("follow_failed", "Anything failed on the server?", "run_shell", '{"command":"systemctl --failed"}',
                  "UNIT LOAD ACTIVE SUB\nbackup.service loaded failed failed\n1 loaded units listed.", [r"(?i)backup"]),
        _followup("follow_search", "Where is the restore runbook?", "search_docs", '{"query":"restore runbook"}',
                  '[{"title":"DB restore","path":"ops/restore-db.md"}]', [r"ops/restore-db\.md"]),
        _followup("follow_uptime", "Server uptime?", "run_shell", '{"command":"uptime"}',
                  " 14:02:11 up 41 days,  3:17,  2 users,  load average: 0.31, 0.40, 0.38", [r"\b41\s+days\b"]),
        _followup("follow_ticket", "Open a ticket for the backup failure.", "create_ticket", '{"title":"backup.service failed","priority":"high"}',
                  '{"id": "OPS-412", "status": "open"}', [r"OPS-412"]),
        _followup("follow_error", "Restart grafana.", "restart_service", '{"name":"grafana"}',
                  'ERROR: Unit grafana.service not found.', [r"(?i)not found|does not exist|doesn't exist|no such"]),
    ]


def no_tool():
    def nt(tid, user, patterns):
        return {"id": tid, "category": "tool_use", "messages": _sys(user), "tools": ALL_TOOLS,
                "expect": {"type": "no_tool", "patterns": patterns}, "max_tokens": 192}
    return [
        nt("notool_greeting", "Thanks, that's all for now!", [r"\w"]),
        nt("notool_fact", "In one word, what is the chemical symbol for gold?", [r"\bAu\b"]),
        nt("notool_explain", "In one sentence, what does DNS do?", [r"(?i)name|domain|address"]),
        nt("notool_math_easy", "What is 7 + 5? No tools needed.", [r"\b12\b"]),
        nt("notool_opinion", "Should I use tabs or spaces in Python? One line.", [r"(?i)space"]),
        nt("notool_translate", "Translate 'good morning' into Italian.", [r"(?i)buongiorno|buon giorno"]),
        nt("notool_definition", "Define 'idempotent' in one sentence.", [r"(?i)same|again|repeat|multiple|once"]),
    ]


def sysadmin():
    a = lambda tid, q, p, f=(): _answer(tid, "sysadmin", q, p, f)  # noqa: E731
    return [
        a("sa_ports", "Which command lists listening TCP sockets with their processes on modern Linux? Give the command only.", [r"\bss\b.*-\w*[lt]\w*[lt]|netstat\b.*-\w*l|lsof\b.*-i"]),
        a("sa_chmod", "What octal mode gives owner read/write and nobody else any access?" + ONLY, [r"\b0?600\b"]),
        a("sa_cron", "Write the crontab time fields for 'every day at 03:30'. Fields only.", [r"^\W*30\s+0?3\s+\*\s+\*\s+\*"]),
        a("sa_cron_weekly", "Crontab time fields for 'every Sunday at 04:00'. Fields only.", [r"0\s+0?4\s+\*\s+\*\s+(0|7|sun)"]),
        a("sa_signal", "Which signal number is SIGKILL?" + ONLY, [_num(9)]),
        a("sa_port_ssh", "Default TCP port for SSH?" + ONLY, [_num(22)]),
        a("sa_port_https", "Default TCP port for HTTPS?" + ONLY, [_num(443)]),
        a("sa_cidr", "How many usable host addresses are in a /26 IPv4 subnet?" + ONLY, [_num(62)]),
        a("sa_cidr2", "What is the netmask of a /20 in dotted decimal?" + ONLY, [r"255\.255\.240\.0"]),
        a("sa_mib", "How many MiB are in 3 GiB?" + ONLY, [r"3,?072"]),
        a("sa_systemd_enable", "Which systemctl subcommand makes a service start at boot? One word.", [r"(?i)\benable\b"]),
        a("sa_grep_count", "Which grep flag prints only the count of matching lines? Give the flag.", [r"(?<![\w-])-c\b|--count"]),
        a("sa_tar", "Give the tar command to extract backup.tar.gz into the current directory.", [r"tar\s+(-?x\w*z\w*f|-?xf|-?z\w*x\w*f|--extract)"]),
        a("sa_wg_port", "What UDP port does WireGuard use by default in most examples (wg-quick docs)?" + ONLY, [r"51820"]),
        a("sa_dmesg_oom", "A process vanished and dmesg shows 'Out of memory: Killed process'. Which kernel component killed it? Short answer.", [r"(?i)oom|out[- ]of[- ]memory"]),
    ]


def coding():
    a = lambda tid, q, p, f=(): _answer(tid, "coding", q, p, f, max_tokens=384)  # noqa: E731
    return [
        a("code_py_reverse", "Write a one-line Python expression that reverses the string s.", [r"s\s*\[\s*::\s*-1\s*\]|reversed\(\s*s\s*\)"]),
        a("code_sql_count", "SQL: count rows in table users where active is true. One statement.", [r"(?i)select\s+count\(\s*\*?\s*\w*\s*\)\s+from\s+users\s+where\s+active"]),
        a("code_regex_ipv4", "Give a regex that matches exactly four dot-separated groups of 1 to 3 digits (no range check).", [r"\\d\{1,3\}|\[0-9\]\{1,3\}"]),
        a("code_bigO", "What is the average time complexity of lookup in a Python dict? Big-O only.", [r"O\(\s*1\s*\)"]),
        a("code_bigO_sort", "Time complexity of comparison sorting in the worst case, best possible? Big-O only.", [r"O\(\s*n\s*\*?\s*log\s*\(?\s*n\s*\)?\s*\)"]),
        a("code_git_undo", "Which git command creates a new commit that undoes commit abc123? Command only.", [r"git\s+revert\s+abc123"]),
        a("code_bash_loop", "Bash: write a for loop that prints the numbers 1 to 5, one per line.", [r"for\s+\w+\s+in\s+(\{1\.\.5\}|1\s+2\s+3\s+4\s+5|\$\(seq\s+(1\s+)?5\))|for\s*\(\(\s*\w+\s*=\s*1"]),
        a("code_bug", "This Python function should return the sum of a list but returns None. Fix it in one word: def s(xs):\n    t = 0\n    for x in xs: t += x\nWhat statement is missing?", [r"(?i)\breturn\b"]),
        a("code_json", "Is this valid JSON: {'a': 1}? Answer yes or no, then why in five words.", [r"(?i)^\W*no\b"]),
        a("code_http_status", "Which HTTP status code means 'Too Many Requests'?" + ONLY, [_num(429)]),
    ]


def study():
    a = lambda tid, q, p, f=(): _answer(tid, "study", q, p, f)  # noqa: E731
    return [
        a("study_photosynthesis", "Which gas do plants take in for photosynthesis?" + ONLY, [r"(?i)carbon dioxide|CO2|CO₂"]),
        a("study_ww2", "In which year did World War II end?" + ONLY, [_num(1945)]),
        a("study_derivative", "What is the derivative of x^3 with respect to x?" + ONLY, [r"3\s*\*?\s*x\s*(\^|\*\*)\s*2|3x²"]),
        a("study_integral", "What is the integral of 2x dx (ignore the constant)?" + ONLY, [r"x\s*(\^|\*\*)\s*2|x²"]),
        a("study_prime", "Is 221 prime? Answer yes or no.", [r"(?i)^\W*no\b"]),
        a("study_capital_au", "Capital of Australia?" + ONLY, [r"(?i)canberra"]),
        a("study_speed_light", "Speed of light in vacuum in km/s, to the nearest thousand?" + ONLY, [r"300,?000|299,?792"]),
        a("study_mitochondria", "Which organelle produces most of a cell's ATP?" + ONLY, [r"(?i)mitochondri"]),
        a("study_pythag", "A right triangle has legs 9 and 12. Length of the hypotenuse?" + ONLY, [_num(15)]),
        a("study_binary", "Write 45 in binary." + ONLY, [r"101101"]),
        a("study_shakespeare", "Who wrote 'Hamlet'?" + ONLY, [r"(?i)shakespeare"]),
        a("study_avogadro", "Avogadro's number to three significant figures, in scientific notation?" + ONLY, [r"6\.02\s*(×|x|\*|e)\s*(10\^?)?\s*\^?23|6\.02e\+?23|6\.02\s*×\s*10²³"]),
    ]


def reasoning():
    a = lambda tid, q, p, f=(): _answer(tid, "reasoning", q, p, f, max_tokens=512)  # noqa: E731
    return [
        a("logic_older", "Ann is older than Ben. Ben is older than Cal. Who is youngest?" + ONLY, [r"(?i)\bcal\b"], [r"(?i)\b(ann|ben)\b"]),
        a("logic_bat_ball", "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. How much is the ball?" + ONLY, [r"0?\.05\b|\b5\s*(cents|c\b|p\b)"]),
        a("logic_machines", "5 machines make 5 widgets in 5 minutes. How many minutes do 100 machines take to make 100 widgets?" + ONLY, [_num(5)]),
        a("logic_lily", "A lily patch doubles daily and covers the lake on day 48. On which day did it cover half?" + ONLY, [_num(47)]),
        a("logic_sequence", "Next number: 2, 6, 12, 20, 30, ?" + ONLY, [_num(42)]),
        a("logic_socks", "A drawer has 10 black and 10 white socks. Minimum socks to take, in the dark, to be sure of a matching pair?" + ONLY, [_num(3)]),
        a("logic_clock", "What is the angle in degrees between the hands of a clock at 3:00?" + ONLY, [_num(90)]),
        a("logic_negation", "If no servers are idle and citadel is a server, is citadel idle? yes or no.", [r"(?i)^\W*no\b"]),
        a("logic_order", "Tasks: B needs A, C needs B, D needs A. Give one valid order to run A, B, C, D as letters separated by commas.",
          [r"^\W*A\W+(B\W+(C\W+D|D\W+C)|D\W+B\W+C)\W*$"]),
        a("logic_units", "A model decodes 12 tokens per second. How many seconds for 300 tokens?" + ONLY, [_num(25)]),
    ]


def build_tasks():
    tasks = (tool_use() + tool_followups() + no_tool() + sysadmin() + coding() + code_output()
             + study() + reasoning() + arithmetic() + scheduling())
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate task id"
    for t in tasks:
        for name in t["tools"] or []:
            assert name in TOOLS, name
    return tasks


if __name__ == "__main__":
    import collections
    ts = build_tasks()
    print(len(ts), dict(collections.Counter(t["category"] for t in ts)))
