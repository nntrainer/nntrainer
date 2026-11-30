#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Samsung Electronics Co., Ltd. All Rights Reserved.

##
# @file run_all.py
# @brief Dependency-free test runner (no pytest needed) with Google Test-style logs.
# @author prachi-t17 <prachi.t@samsung.com>

"""Dependency-free test runner (no pytest needed) with Google Test-style logs.

Discovers test_*.py in this folder and runs every test_* function in them, in
order. For each test it prints [ RUN      ], the test's description (its
docstring) and everything the test logged -- the pipeline's JSON events as
readable lines -- then [       OK ] or [  FAILED  ] with the time it took, and
at the end a summary like Google Test's. Exits with 1 when a test failed.

  python -B tests/run_all.py [--filter PATTERNS] [--brief] [--log FILE]

  --filter  as --gtest_filter: ':'-separated fnmatch patterns on suite.test,
            and after a '-' the patterns to leave out ("test_lfm2.*-*torch*")
  --brief   show a test's logs only when it fails
  --log     also write the whole log to FILE (UTF-8)

`pytest` also works if installed.
"""
import argparse
import contextlib
import fnmatch
import importlib.util
import io
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.dirname(HERE)
for _path in (ENGINE, HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

BAR, LINE = "[==========]", "[----------]"
RUN, OK, FAILED, PASSED = "[ RUN      ]", "[       OK ]", "[  FAILED  ]", "[  PASSED  ]"
EVENT_WIDTH = 160  # other pipeline events (graphs, files, ...) are shortened to this

#: The log lines of the test that is running (None between tests).
_RUNNING = {"lines": None}


def _load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _count(num: int, word: str) -> str:
    return f"{num} {word}" + ("" if num == 1 else "s")


def selected(name: str, pattern: str) -> bool:
    """True when `name` (suite.test) passes a Google Test-style filter:
    POSITIVE[:POSITIVE...][-NEGATIVE[:NEGATIVE...]], fnmatch patterns."""
    if not pattern:
        return True
    positive, _, negative = pattern.partition("-")
    wanted = [p for p in positive.split(":") if p] or ["*"]
    unwanted = [p for p in negative.split(":") if p]
    return any(fnmatch.fnmatchcase(name, p) for p in wanted) and not any(
        fnmatch.fnmatchcase(name, p) for p in unwanted
    )


def _event_of(line: str):
    """The pipeline event (core/events.py) a printed JSON line is, or None."""
    if not line.startswith("{"):
        return None
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) and "event" in event else None


def describe(event: dict) -> str:
    """A pipeline event (core/events.py) as one short readable line."""
    kind = event["event"]
    if kind == "agent_status":
        detail = event.get("detail")
        status = f"[{event.get('agent', '')}] {event.get('status', '')}"
        return status + (f": {detail}" if detail else "")
    if kind == "log":
        return f"[log:{event.get('level', 'info')}] {event.get('message', '')}"
    if kind == "error":
        return f"[error] {event.get('agent', '')}: {event.get('message', '')}"
    rest = json.dumps(
        {k: v for k, v in event.items() if k not in ("event", "seq", "ts")}, default=str
    )
    if len(rest) > EVENT_WIDTH:
        rest = rest[:EVENT_WIDTH - 3] + "..."
    return f"[{kind}] {rest}"


def discover(pattern: str) -> list:
    """[(suite, [(test name, function)], import error)] of the test files the
    filter selects, in order. A file that cannot be imported is always listed."""
    suites = []
    for fname in sorted(os.listdir(HERE)):
        if not (fname.startswith("test_") and fname.endswith(".py")):
            continue
        suite = fname[:-3]
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                mod = _load(os.path.join(HERE, fname))
        # a test file that fails to import is reported as a failure, whatever the error
        except (Exception, SystemExit):  # pylint: disable=broad-except
            suites.append((suite, [], buf.getvalue() + traceback.format_exc()))
            continue
        tests = [
            (name, getattr(mod, name))
            for name in sorted(dir(mod))
            if name.startswith("test_")
            and callable(getattr(mod, name))
            and selected(f"{suite}.{name}", pattern)
        ]
        if tests:
            suites.append((suite, tests, ""))
    return suites


class Capture(io.StringIO):
    """What a test prints, line by line, into its log. Pipeline events are left
    out here: record_events() logs every one of them, also those a test
    captures itself."""

    def __init__(self, lines: list):
        super().__init__()
        self.lines = lines
        self.partial = ""

    def write(self, text: str) -> int:
        self.partial += text
        *done, self.partial = self.partial.split("\n")
        self.lines.extend(line for line in done if _event_of(line) is None)
        return len(text)

    def finish(self) -> None:
        """Log what is left after the last newline."""
        if self.partial and _event_of(self.partial) is None:
            self.lines.append(self.partial)
        self.partial = ""


def record_events() -> None:
    """Log the pipeline events of the running test as they are emitted
    (EventBus.emit still writes them to stdout as before)."""
    try:
        events = importlib.import_module("core.events")
    except ImportError:
        return
    original = events.EventBus.emit
    if getattr(original, "run_all_records", False):
        return

    def emit(self, payload: dict) -> None:
        original(self, payload)
        lines = _RUNNING["lines"]
        if lines is not None:
            lines.append(describe(payload))

    emit.run_all_records = True
    events.EventBus.emit = emit


def run_test(func):
    """Run one test with everything it logs captured:
    (passed, milliseconds, log lines, traceback or "")."""
    lines: list = []
    capture = Capture(lines)
    error = ""
    _RUNNING["lines"] = lines
    start = time.perf_counter()
    try:
        with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
            try:
                func()
            # a test failure of any kind is counted, including code under test calling sys.exit
            except (Exception, SystemExit):  # pylint: disable=broad-except
                error = traceback.format_exc()
    finally:
        _RUNNING["lines"] = None
        capture.finish()
    return not error, int((time.perf_counter() - start) * 1000), lines, error


def _indent(say, text: str) -> None:
    for line in text.splitlines():
        say(("  " + line).rstrip())


def _about(func) -> str:
    """The test's docstring's first paragraph, on one line."""
    return " ".join((func.__doc__ or "").strip().split("\n\n")[0].split())


def _run_suite(say, suite: str, tests: list, brief: bool):
    """Run one file's tests; returns (passed, failed names, milliseconds)."""
    passed, failed, total_ms = 0, [], 0
    say(f"{LINE} {_count(len(tests), 'test')} from {suite}")
    for name, func in tests:
        full = f"{suite}.{name}"
        say(f"{RUN} {full}")
        succeeded, millis, lines, error = run_test(func)
        total_ms += millis
        if not succeeded or not brief:
            for line in ([_about(func)] if _about(func) else []) + lines:
                _indent(say, line)
        if succeeded:
            passed += 1
            say(f"{OK} {full} ({millis} ms)")
        else:
            _indent(say, error.rstrip())
            failed.append(full)
            say(f"{FAILED} {full} ({millis} ms)")
    say(f"{LINE} {_count(len(tests), 'test')} from {suite} ({total_ms} ms total)")
    say()
    return passed, failed, total_ms


def _summary(say, counts: dict, failed: list) -> None:
    """counts: total, suites, passed and ms of the whole run."""
    say(f"{LINE} Global test environment tear-down")
    say(f"{BAR} {_count(counts['total'], 'test')} from {_count(counts['suites'], 'test suite')}"
        f" ran. ({counts['ms']} ms total)")
    say(f"{PASSED} {_count(counts['passed'], 'test')}.")
    if failed:
        say(f"{FAILED} {_count(len(failed), 'test')}, listed below:")
        for name in failed:
            say(f"{FAILED} {name}")
        say()
        say(f"{len(failed)} FAILED TEST" + ("" if len(failed) == 1 else "S"))


def _printer(stream, handle):
    """say(text): one line to the console and, with --log, to the log file."""
    def say(text: str = "") -> None:
        for target in (stream, handle):
            if target is None:
                continue
            try:
                target.write(text + "\n")
            except UnicodeEncodeError:  # a console that cannot show every character
                encoding = getattr(target, "encoding", None) or "ascii"
                target.write((text + "\n").encode(encoding, "replace").decode(encoding))
        stream.flush()
    return say


def _run(args, say) -> int:
    record_events()
    suites = discover(args.filter)
    total = sum(len(tests) for _suite, tests, _error in suites)
    if args.filter:
        say(f"Note: filter = {args.filter}")
    say(f"{BAR} Running {_count(total, 'test')} from {_count(len(suites), 'test suite')}.")
    say(f"{LINE} Global test environment set-up.")
    passed, failed, total_ms = 0, [], 0
    for suite, tests, error in suites:
        if error:
            say(f"{LINE} {suite} could not be loaded")
            _indent(say, error.rstrip())
            say(f"{FAILED} {suite} (import)")
            say()
            failed.append(f"{suite} (import)")
            continue
        suite_passed, suite_failed, millis = _run_suite(say, suite, tests, args.brief)
        passed += suite_passed
        failed += suite_failed
        total_ms += millis
    _summary(say, {"total": total, "suites": len(suites), "passed": passed, "ms": total_ms}, failed)
    return 1 if failed else 0


def main(argv=None) -> int:
    """Run the selected tests with a Google Test-style log; 1 when any failed."""
    parser = argparse.ArgumentParser(
        prog="python -B tests/run_all.py",
        description="Run the workbench engine tests, with a Google Test-style log.",
    )
    parser.add_argument("--filter", default="",
                        help='as --gtest_filter, on suite.test: "test_lfm2.*-*torch*"')
    parser.add_argument("--brief", action="store_true",
                        help="show a test's logs only when it fails")
    parser.add_argument("--log", default="", help="also write the whole log to this file (UTF-8)")
    args = parser.parse_args(argv)
    with (open(args.log, "w", encoding="utf-8", newline="\n") if args.log
          else contextlib.nullcontext()) as handle:
        return _run(args, _printer(sys.stdout, handle))


if __name__ == "__main__":
    raise SystemExit(main())
