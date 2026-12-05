"""Silero VAD v5 ONNX wrapper running on CPU via onnxruntime."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

DEFAULT_VAD_MODEL = Path("models/vad/silero_vad.onnx")


class SileroVAD:
    """Stateful Silero VAD v5 processor for 512-sample (32 ms) 16 kHz frames."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_VAD_MODEL,
        threshold: float = 0.5,
        sample_rate: int = 16000,
    ) -> None:
        self.model_path = Path(model_path)
        self.threshold = threshold
        self.sample_rate = sample_rate
        self._context_size = 64 if sample_rate == 16000 else 32

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._sr = np.array(sample_rate, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        """Compute speech probability for a 512-sample float32 frame in [-1, 1]."""
        if frame.ndim == 1:
            x = frame[np.newaxis, :]
        else:
            x = frame
        if x.dtype != np.float32:
            x = x.astype(np.float32)

        x_with_ctx = np.concatenate((self._context, x), axis=1)
        self._context = x_with_ctx[:, -self._context_size :]

        out, new_state = self._session.run(
            None,
            {
                "input": x_with_ctx,
                "state": self._state,
                "sr": self._sr,
            },
        )
        self._state = new_state
        return float(out[0, 0])

    def is_speech(self, frame: np.ndarray) -> tuple[bool, float]:
        p = self.prob(frame)
        return (p >= self.threshold), p
