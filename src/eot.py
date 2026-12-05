"""Smart Turn v3.2 CPU ONNX End-of-Turn detector (zero PyTorch)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.eot_features import extract_eot_features

DEFAULT_EOT_MODEL = Path("models/turn/smart-turn-v3.2-cpu.onnx")


@dataclass(frozen=True, slots=True)
class EOTResult:
    is_complete: bool
    probability: float
    infer_ms: float


class SmartTurnEOT:
    """Runs smart-turn-v3.2-cpu.onnx on the trailing 8-second audio window."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_EOT_MODEL,
        threshold: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path)
        self.threshold = threshold
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, audio_f32: np.ndarray) -> EOTResult:
        t0 = time.perf_counter()
        features = extract_eot_features(audio_f32)
        logits = self._session.run(None, {"input_features": features})[0]
        # smart-turn-v3.2-cpu.onnx already outputs post-sigmoid probability in [0, 1]
        prob = float(np.clip(np.asarray(logits).reshape(-1)[0], 0.0, 1.0))
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return EOTResult(
            is_complete=(prob >= self.threshold),
            probability=prob,
            infer_ms=infer_ms,
        )
