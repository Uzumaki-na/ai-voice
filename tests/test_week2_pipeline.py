"""Week 2 pipeline tests: ClauseChunker, SmartTurnEOT ONNX, WhisperSTT cancel, and Llama SSE."""

from __future__ import annotations

import threading
import numpy as np

from src.chunker import ClauseChunker
from src.eot import SmartTurnEOT


def test_clause_chunker_first_chunk_and_protections() -> None:
    c = ClauseChunker(first_chunk_words=4)
    tokens = ["Hello ", "there, ", "I ", "can ", "help ", "Dr. ", "A. ", "B. ", "Smith ", "with ", "3.14 ", "at ", "example.com. ", "Done! "]
    emitted: list[str] = []
    for t in tokens:
        emitted.extend(c.push(t))
    emitted.extend(c.flush())

    assert emitted[0] == "Hello there, I can"
    assert "Dr. A. B. Smith with 3.14 at example.com." in emitted[1]
    assert emitted[2] == "Done!"

    # Short sentences before first_chunk_words must still batch into Chunk #1
    c2 = ClauseChunker(first_chunk_words=4)
    e2: list[str] = []
    for t in ["One. ", "Two. ", "Three. ", "Four. ", "Five. "]:
        e2.extend(c2.push(t))
    e2.extend(c2.flush())
    assert e2[0] == "One. Two. Three. Four."


def test_smart_turn_eot_onnx_inference() -> None:
    eot = SmartTurnEOT()
    rng = np.random.default_rng(7)
    audio = (0.1 * rng.standard_normal(16000 * 3)).astype(np.float32)
    res = eot.predict(audio)
    assert 0.0 <= res.probability <= 1.0
    assert isinstance(res.is_complete, bool)
    assert res.infer_ms > 0.0


def test_whisper_stt_cooperative_cancel_on_cpu() -> None:
    from src.stt import DEFAULT_STT_MODEL_CPU, WhisperSTT

    stt = WhisperSTT(DEFAULT_STT_MODEL_CPU, device="cpu", compute_type="int8")
    try:
        ev = threading.Event()
        ev.set()
        audio = np.zeros(16000, dtype=np.float32)
        res = stt.transcribe_sync(audio, cancel_event=ev)
        assert res.cancelled is True
        assert res.text == ""
    finally:
        stt.close()
