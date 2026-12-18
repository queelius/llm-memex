"""Tests for llm_memex._display: terminal-safe text (D15).

The CLI-level checks (every human-facing output path, with hostile values
from a database, an import and argv) are in test_terminal_safety.py, which
shares the hostile values defined here.
"""

from llm_memex._display import (
    REPLACEMENT,
    display,
)








class TestDisplay:

    def test_every_c0_c1_and_bidi_control_is_replaced(self):
        controls = (
            [chr(c) for c in range(0x20) if c != 0x09]
            + [chr(c) for c in range(0x7F, 0xA0)]
            + [chr(c) for c in range(0x202A, 0x202F)]
            + [chr(c) for c in range(0x2066, 0x206A)]
        )
        assert display("".join(controls)) == REPLACEMENT * len(controls)








