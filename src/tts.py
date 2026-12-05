"""Piper CPU TTS wrapper using piper_tts with pinned ONNX Runtime threads (zero PyTorch)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import onnxruntime as ort
from piper_tts import PiperConfig, PiperVoice
from piper_tts.voice import ESPEAK_DATA_DIR

DEFAULT_PIPER_MODEL = Path("models/piper/en_US-lessac-medium.onnx")


@dataclass(frozen=True, slots=True)
class SynthesizedClause:
    pcm_bytes: bytes
    sample_rate: int
    num_samples: int
    duration_ms: float
    synth_ms: float


class PiperTTS:
    """CPU-bound Piper ONNX synthesizer with pinned intra/inter op threads."""

    def __init__(self, model_path: str | Path = DEFAULT_PIPER_MODEL) -> None:
        self.model_path = Path(model_path)
        config_path = Path(f"{self.model_path}.json")
        with config_path.open("r", encoding="utf-8") as f:
            config_dict = json.load(f)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._voice = PiperVoice(
            config=PiperConfig.from_dict(config_dict),
            session=session,
            espeak_data_dir=Path(ESPEAK_DATA_DIR),
            download_dir=Path.cwd(),
        )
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
