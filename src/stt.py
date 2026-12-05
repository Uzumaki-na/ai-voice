"""faster-whisper STT wrapper with cooperative cancellation and drain-time tracking."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

DEFAULT_STT_MODEL_GPU = Path("models/whisper/small.en")
DEFAULT_STT_MODEL_CPU = Path("models/whisper/tiny.en")


def _register_nvidia_dlls() -> None:
    """Register nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLL dirs on Windows if present."""
    if sys.platform != "win32":
        return
    site_pkgs = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not site_pkgs.exists():
        return
    for sub in ("cublas", "cudnn"):
        bin_dir = site_pkgs / sub / "bin"
        if bin_dir.exists():
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = f"{bin_dir};{os.environ.get('PATH', '')}"


_register_nvidia_dlls()


@dataclass(frozen=True, slots=True)
class STTResult:
    text: str
    infer_ms: float
    cancelled: bool
    cancel_drain_ms: float = 0.0


class WhisperSTT:
    """CTranslate2 faster-whisper wrapper running on a 2-worker pool."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_STT_MODEL_GPU,
        device: str = "cuda",
        compute_type: str = "int8",
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.compute_type = compute_type
        self.actual_device = device
        self._model = WhisperModel(
            str(self.model_path),
            device=device,
            compute_type=compute_type,
            cpu_threads=2,
            num_workers=1,
        )
        if device == "cuda":
            try:
                segs, _ = self._model.transcribe(
                    np.zeros(3200, dtype=np.float32),
                    language="en",
                    beam_size=1,
                    best_of=1,
                    vad_filter=False,
                )
                list(segs)
            except Exception as exc:
                print(f"[stt] CUDA STT unavailable ({exc}); falling back to CPU {compute_type}")
                del self._model
                self.actual_device = "cpu"
                self._model = WhisperModel(
                    str(self.model_path),
                    device="cpu",
                    compute_type=compute_type,
                    cpu_threads=2,
                    num_workers=1,
                )
        # 2-worker pool so a draining cancelled turn never blocks the next turn
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stt")

    def transcribe_sync(
        self,
        audio_f32: np.ndarray,
        cancel_event: threading.Event | None = None,
    ) -> STTResult:
        if cancel_event is not None and cancel_event.is_set():
            return STTResult(text="", infer_ms=0.0, cancelled=True, cancel_drain_ms=0.0)

        t0 = time.perf_counter()
        segments, _ = self._model.transcribe(
            audio_f32,
            language="en",
            beam_size=1,
            best_of=1,
            vad_filter=False,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        parts: list[str] = []
        for seg in segments:
            if cancel_event is not None and cancel_event.is_set():
                drain_ms = (time.perf_counter() - t0) * 1000.0
                return STTResult(text="", infer_ms=drain_ms, cancelled=True, cancel_drain_ms=drain_ms)
            parts.append(seg.text)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if cancel_event is not None and cancel_event.is_set():
            return STTResult(text="", infer_ms=elapsed_ms, cancelled=True, cancel_drain_ms=elapsed_ms)

        return STTResult(
            text=" ".join(p.strip() for p in parts).strip(),
            infer_ms=elapsed_ms,
            cancelled=False,
            cancel_drain_ms=0.0,
        )

    async def transcribe(
        self,
        audio_f32: np.ndarray,
        cancel_event: threading.Event | None = None,
    ) -> STTResult:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.transcribe_sync, audio_f32, cancel_event)

    def close(self) -> None:
        self._executor.shutdown(wait=False)
