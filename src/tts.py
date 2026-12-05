"""Piper CPU TTS wrapper using piper_tts (zero PyTorch)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from piper_tts import PiperVoice

DEFAULT_PIPER_MODEL = Path("models/piper/en_US-lessac-medium.onnx")


@dataclass(frozen=True, slots=True)
class SynthesizedClause:
    pcm_bytes: bytes
    sample_rate: int
    num_samples: int
    duration_ms: float
    synth_ms: float


class PiperTTS:
    """CPU-bound Piper ONNX synthesizer."""

    def __init__(self, model_path: str | Path = DEFAULT_PIPER_MODEL) -> None:
        self.model_path = Path(model_path)
        self._voice = PiperVoice.load(str(self.model_path))
        self.sample_rate = int(self._voice.config.sample_rate)

    def synthesize(self, text: str) -> SynthesizedClause:
        cleaned = text.strip()
        if not cleaned:
            return SynthesizedClause(
                pcm_bytes=b"",
                sample_rate=self.sample_rate,
                num_samples=0,
                duration_ms=0.0,
                synth_ms=0.0,
            )
        t0 = time.perf_counter()
        chunks = list(self._voice.synthesize(cleaned))
        synth_ms = (time.perf_counter() - t0) * 1000.0
        pcm_bytes = b"".join(c.audio_int16_bytes for c in chunks)
        num_samples = len(pcm_bytes) // 2
        duration_ms = (num_samples / self.sample_rate) * 1000.0 if self.sample_rate else 0.0
        return SynthesizedClause(
            pcm_bytes=pcm_bytes,
            sample_rate=self.sample_rate,
            num_samples=num_samples,
            duration_ms=duration_ms,
            synth_ms=synth_ms,
        )
