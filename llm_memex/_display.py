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

Only the text written to a terminal goes through here. Stored data and
machine formats (JSON, arkiv, the exporters' files) stay byte-exact.
"""
from __future__ import annotations

import logging
import re

REPLACEMENT = "\ufffd"

# C0 except tab (0x09), then DEL and C1 (0x7f-0x9f).
_SINGLE_LINE = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
# The same, keeping newline (0x0a) as well, and leaving bidi controls to the
# text: a multi-line body may be in a right-to-left script.
_MULTI_LINE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def display(value: object, *, multiline: bool = False) -> str:
    """*value* as text that is safe to write to a terminal.

    *multiline* keeps newlines (a CRLF counts as one newline) for a view that
    is meant to span lines, such as a message body.
    """
    text = value if isinstance(value, str) else str(value)
    if multiline:
        return _MULTI_LINE.sub(REPLACEMENT, text.replace("\r\n", "\n"))
    return _SINGLE_LINE.sub(REPLACEMENT, text)


class DisplayFormatter(logging.Formatter):
    """A log formatter for a terminal: each message is one safe line.

    Importers log file names, thread ids and exception text from the source,
    so the message goes through :func:`display`; a traceback or stack keeps
    its line breaks and loses only its control bytes.
    """

    def format(self, record: logging.LogRecord) -> str:
        # Another handler's formatter may have cached a raw traceback.
        if record.exc_text:
            record.exc_text = display(record.exc_text, multiline=True)
        return super().format(record)

    def formatMessage(self, record: logging.LogRecord) -> str:
        return display(super().formatMessage(record))

    def formatException(self, ei) -> str:
        return display(super().formatException(ei), multiline=True)

    def formatStack(self, stack_info: str) -> str:
        return display(super().formatStack(stack_info), multiline=True)
