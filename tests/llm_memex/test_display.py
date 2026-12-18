"""Tests for llm_memex._display: terminal-safe text (D15).

The CLI-level checks (every human-facing output path, with hostile values
from a database, an import and argv) are in test_terminal_safety.py, which
shares the hostile values defined here.
"""
import logging
import re
import sys
from pathlib import Path

from llm_memex._display import (
    REPLACEMENT,
    DisplayFormatter,
    display,
    display_lines,
    excepthook,
    guard_terminal,
)

CLEAR = "\x1b[2J"                      # erase the screen
CLIPBOARD = "\x1b]52;c;cHduZWQ=\x07"   # OSC 52 clipboard write
CSI_C1 = "\x9b"                        # 8-bit CSI (C1)
RLO = "\u202e"                         # right-to-left override
HOSTILE = f"T{CLEAR}a{CLIPBOARD}b{CSI_C1}6n{RLO}gpj.exe\nforged line"
# Control bytes inside the first 12 characters, which some views truncate to.
HOSTILE_ID = f"c{CLEAR}{CSI_C1}{RLO}\nid"
HOSTILE_MSG_ID = f"m{CLIPBOARD}\nx"
BODY = f"hello secret {CLEAR}body{CSI_C1}\r\nsecond line {RLO}rtl"

# Anything a terminal acts on, except tab and newline.
_RAW = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_BIDI = re.compile(r"[\u202a-\u202e\u2066-\u2069]")


def _assert_safe(text: str) -> None:
    assert not _RAW.search(text), repr(text)


def _assert_safe_line(text: str) -> None:
    _assert_safe(text)
    assert not _BIDI.search(text), repr(text)


class TestDisplay:
    def test_single_line_replaces_controls_newlines_and_bidi(self):
        shown = display(HOSTILE + "\ttab\x7fdel\x00nul\r")
        _assert_safe_line(shown)
        assert "\n" not in shown
        assert "\ttab" in shown
        assert shown.startswith(f"T{REPLACEMENT}[2Ja{REPLACEMENT}]52;c;")
        assert f"6n{REPLACEMENT}gpj.exe{REPLACEMENT}forged line" in shown

    def test_every_c0_c1_and_bidi_control_is_replaced(self):
        controls = (
            [chr(c) for c in range(0x20) if c != 0x09]
            + [chr(c) for c in range(0x7F, 0xA0)]
            + [chr(c) for c in range(0x202A, 0x202F)]
            + [chr(c) for c in range(0x2066, 0x206A)]
        )
        assert display("".join(controls)) == REPLACEMENT * len(controls)

    def test_ordinary_text_is_unchanged(self):
        text = "Résumé · 日本語 · עברית\u200f · emoji \U0001f600 · tab\there"
        assert display(text) == text

    def test_multiline_keeps_newlines_and_bidi(self):
        shown = display(BODY, multiline=True)
        _assert_safe(shown)
        assert shown.endswith(f"body{REPLACEMENT}\nsecond line {RLO}rtl")
        assert display("a\rb", multiline=True) == f"a{REPLACEMENT}b"

    def test_lines_keep_newlines_and_lose_bidi(self):
        shown = display_lines(BODY)
        _assert_safe(shown)
        assert not _BIDI.search(shown)
        assert shown.endswith(f"body{REPLACEMENT}\nsecond line {REPLACEMENT}rtl")
        for line in display_lines(HOSTILE).split("\n"):
            _assert_safe_line(line)

    def test_non_strings(self):
        assert display(None) == "None"
        assert display({"k": "\x1b"}) == "{'k': '\\x1b'}"
        assert display(Path("/tmp/x\x1b")) == f"/tmp/x{REPLACEMENT}"


class TestDisplayFormatter:
    def _record(self, msg, *args, exc_info=None):
        return logging.LogRecord("t", logging.WARNING, __file__, 1, msg, args,
                                 exc_info)

    def test_message_is_one_safe_line(self):
        out = DisplayFormatter("%(message)s").format(
            self._record("Skipping %s: %s", HOSTILE, HOSTILE))
        _assert_safe_line(out)
        assert out == display(f"Skipping {HOSTILE}: {HOSTILE}")

    def test_traceback_keeps_its_lines(self):
        try:
            raise ValueError(HOSTILE)
        except ValueError:
            record = self._record("failed", exc_info=sys.exc_info())
        out = DisplayFormatter("%(message)s").format(record)
        for line in out.split("\n"):
            _assert_safe_line(line)
        assert out.startswith("failed\nTraceback (most recent call last):\n")

    def test_a_raw_traceback_cached_by_another_formatter_is_cleaned(self):
        try:
            raise ValueError(HOSTILE)
        except ValueError:
            record = self._record("failed", exc_info=sys.exc_info())
        logging.Formatter().format(record)  # caches the raw exc_text
        assert CLEAR in record.exc_text
        _assert_safe(DisplayFormatter("%(message)s").format(record))


class TestLastResort:
    def _raise(self):
        try:
            raise ValueError(HOSTILE)
        except ValueError:
            return sys.exc_info()

    def test_excepthook_prints_a_safe_traceback(self, capsys):
        excepthook(*self._raise())
        err = capsys.readouterr().err
        assert err.startswith("Traceback (most recent call last):\n")
        for line in err.split("\n"):
            _assert_safe_line(line)
        assert display_lines(f"ValueError: {HOSTILE}\n") in err

    def test_guard_installs_the_hook_and_a_safe_last_resort(self, capsys):
        """The conftest fixture puts both back after the test."""
        guard_terminal()
        assert sys.excepthook is excepthook
        logger = logging.getLogger("d15.unconfigured")
        logger.propagate = False  # no handler anywhere: the last resort
        try:
            logger.info("quiet %s", HOSTILE)  # below WARNING, as before
            logger.warning("Skipping %s", HOSTILE, exc_info=self._raise())
        finally:
            logger.propagate = True
        err = capsys.readouterr().err
        assert err.startswith(display(f"Skipping {HOSTILE}") + "\nTraceback")
        assert "quiet" not in err
        for line in err.split("\n"):
            _assert_safe_line(line)
