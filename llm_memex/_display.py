"""Terminal-safe display of archive and source values (decision D15).

A value the CLI shows a person (a title, id, tag, path, note, message body,
or error text that echoes input) can come from a hostile source: an arkiv
bundle, a platform export, a file name in an import tree. Raw control bytes
in it reach the terminal and can clear or rewrite the screen, set the window
title, plant an OSC 8 link or, in some terminals, write the clipboard
(OSC 52). :func:`display` replaces every C0 control except tab, DEL and
every C1 control (0x80-0x9f) with U+FFFD. A single-line field also loses its
newlines and the Unicode bidi embedding, override and isolate controls
(U+202A-U+202E, U+2066-U+2069), which could disguise the text around them.

A traceback goes through :func:`display_lines`: it keeps its line breaks,
and each line is treated as a single-line field. :func:`guard_terminal` routes
the process's last-resort output (an uncaught exception's traceback, and a
log record when nothing configured logging) through these helpers.

Only the text written to a terminal goes through here. Stored data and
machine formats (JSON, arkiv, the exporters' files) stay byte-exact.
"""
from __future__ import annotations

import logging
import re
import sys
import traceback

REPLACEMENT = "\ufffd"

# C0 except tab (0x09), then DEL and C1 (0x7f-0x9f).
_SINGLE_LINE = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
# The same, keeping newline (0x0a) as well, and leaving bidi controls to the
# text: a multi-line body may be in a right-to-left script.
_MULTI_LINE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# Newline kept, bidi controls replaced: for a traceback, which is not prose.
_LINES = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def display(value: object, *, multiline: bool = False) -> str:
    """*value* as text that is safe to write to a terminal.

    *multiline* keeps newlines (a CRLF counts as one newline) for a view that
    is meant to span lines, such as a message body.
    """
    text = value if isinstance(value, str) else str(value)
    if multiline:
        return _MULTI_LINE.sub(REPLACEMENT, text.replace("\r\n", "\n"))
    return _SINGLE_LINE.sub(REPLACEMENT, text)


def display_lines(value: object) -> str:
    """*value* as safe text that keeps its line breaks, each line safe as a
    single-line field (bidi controls replaced too).

    For a traceback or other diagnostic: its last line is an exception
    message that may quote a source record, and nothing in it needs a
    bidi override.
    """
    text = value if isinstance(value, str) else str(value)
    return _LINES.sub(REPLACEMENT, text.replace("\r\n", "\n"))


class DisplayFormatter(logging.Formatter):
    """A log formatter for a terminal: each message is one safe line.

    Importers log file names, thread ids and exception text from the source,
    so the message goes through :func:`display`; a traceback or stack keeps
    its line breaks and goes through :func:`display_lines`.
    """

    def format(self, record: logging.LogRecord) -> str:
        # Another handler's formatter may have cached a raw traceback.
        if record.exc_text:
            record.exc_text = display_lines(record.exc_text)
        return super().format(record)

    def formatMessage(self, record: logging.LogRecord) -> str:
        return display(super().formatMessage(record))

    def formatException(self, ei) -> str:
        return display_lines(super().formatException(ei))

    def formatStack(self, stack_info: str) -> str:
        return display_lines(super().formatStack(stack_info))


def excepthook(exc_type, exc, tb) -> None:
    """``sys.excepthook``: Python's own traceback, through :func:`display_lines`.

    An uncaught error's message can quote its source (a user importer's
    parse error that echoes a record), so it must not reach stderr raw.
    """
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    sys.stderr.write(display_lines(text))
    sys.stderr.flush()


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is when a record is emitted, as
    logging's own last-resort handler does."""

    def __init__(self, level: int = logging.NOTSET) -> None:
        logging.Handler.__init__(self, level)

    @property
    def stream(self):
        return sys.stderr


def guard_terminal() -> None:
    """Make the process's last-resort output terminal-safe.

    Installs :func:`excepthook`, and replaces ``logging.lastResort`` (which
    prints a WARNING or worse when no handler is configured) with one that
    formats through :class:`DisplayFormatter`. Code that configures logging
    itself keeps its own handlers. Called first thing by the CLI.
    """
    sys.excepthook = excepthook
    handler = _StderrHandler(logging.WARNING)
    handler.setFormatter(DisplayFormatter())
    logging.lastResort = handler
