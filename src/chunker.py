"""Micro-clause token chunker for low-TTFA TTS streaming."""

from __future__ import annotations

import re

_PROTECTED_ABBREVS = (
    "dr.",
    "mr.",
    "mrs.",
    "ms.",
    "prof.",
    "sr.",
    "jr.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "u.s.",
    "a.m.",
    "p.m.",
)

_SENTENCE_END_RE = re.compile(r"([.!?]+)(\s+|$)")
_DECIMAL_RE = re.compile(r"\d\.\d")
_INITIAL_RE = re.compile(r"(?:^|\s)[A-Za-z]\.$")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[a-zA-Z0-9-]+\.(com|org|net|io|ai|dev|edu|gov)\b)")


def _is_protected_boundary(text: str, punct_end_idx: int) -> bool:
    """Return True if the punctuation at punct_end_idx is inside an abbreviation, initial, decimal, or URL."""
    prefix = text[:punct_end_idx].lower()
    for abbr in _PROTECTED_ABBREVS:
        if prefix.endswith(abbr):
            return True
    if _INITIAL_RE.search(text[:punct_end_idx]):
        return True
    # Check decimal like 3.14
    window_start = max(0, punct_end_idx - 2)
    window_end = min(len(text), punct_end_idx + 2)
    if _DECIMAL_RE.search(text[window_start:window_end]):
        return True
    # Check URL token: only protect internal dots (e.g. example.com), not a trailing sentence period (example.com.)
    token_start = text.rfind(" ", 0, punct_end_idx) + 1
    token_end = text.find(" ", punct_end_idx)
    if token_end == -1:
        token_end = len(text)
    if punct_end_idx < token_end:
        token = text[token_start:token_end]
        if _URL_RE.search(token):
            return True
    return False


class ClauseChunker:
    """Splits streaming LLM tokens into a fast 3-5 word Chunk #1 and rule-aware Chunk #2+."""

    def __init__(self, first_chunk_words: int = 3) -> None:
        self.first_chunk_words = first_chunk_words
        self._buffer = ""
        self._emitted_first = False

    def reset(self) -> None:
        self._buffer = ""
        self._emitted_first = False

    def push(self, token: str) -> list[str]:
        if not token:
            return []
        self._buffer += token
        clauses: list[str] = []

        if not self._emitted_first:
            # Flush Chunk #1 at 3-5 words (once we have a trailing space or punctuation after >= first_chunk_words)
            words = self._buffer.strip().split()
            if len(words) >= self.first_chunk_words and self._buffer.endswith((" ", ",", ".", "!", "?", ";", ":")):
                clause = self._buffer.strip()
                if clause:
                    clauses.append(clause)
                    self._buffer = ""
                    self._emitted_first = True
            return clauses

        while True:
            emitted = False
            for match in _SENTENCE_END_RE.finditer(self._buffer):
                punct_end = match.end(1)
                if match.group(2) == "":
                    # Wait for trailing whitespace or flush() so decimals/URLs aren't split mid-token
                    continue
                if _is_protected_boundary(self._buffer, punct_end):
                    continue
                clause = self._buffer[:punct_end].strip()
                self._buffer = self._buffer[match.end() :]
                if clause:
                    clauses.append(clause)
                    self._emitted_first = True
                emitted = True
                break
            if not emitted:
                break

        return clauses

    def flush(self) -> list[str]:
        rem = self._buffer.strip()
        self._buffer = ""
        if rem:
            self._emitted_first = True
            return [rem]
        return []
