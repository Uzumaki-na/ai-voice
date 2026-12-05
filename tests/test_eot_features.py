"""Offline feature-parity test against HuggingFace WhisperFeatureExtractor.

Run in an isolated dev environment with `transformers` installed:
    uv run --no-project --with transformers --with numpy --with pytest pytest tests/test_eot_features.py
"""

from __future__ import annotations

import numpy as np
import pytest

from src.eot_features import N_SAMPLES, extract_eot_features, prepare_eot_waveform

transformers = pytest.importorskip("transformers")


def test_eot_features_parity_short_exact_long() -> None:
    fe = transformers.WhisperFeatureExtractor(chunk_length=8, do_normalize=True)
    rng = np.random.default_rng(42)

    for label, length in [("short_2s", 32000), ("exact_8s", N_SAMPLES), ("long_12s", 192000)]:
        raw = (0.3 * rng.standard_normal(length)).astype(np.float32)
        ours = extract_eot_features(raw)

        # Match the exact left-pad / trailing-8s contract fed to WhisperFeatureExtractor
        if raw.size > N_SAMPLES:
            ref_in = raw[-N_SAMPLES:]
        elif raw.size < N_SAMPLES:
            ref_in = np.pad(raw, (N_SAMPLES - raw.size, 0), mode="constant")
        else:
            ref_in = raw

        ref = fe(ref_in, sampling_rate=16000, do_normalize=True, return_tensors="np")["input_features"]
        assert ours.shape == (1, 80, 800), label
        assert ref.shape == (1, 80, 800), label
        max_diff = float(np.max(np.abs(ours - ref)))
        assert np.allclose(ours, ref, atol=1e-4), f"{label} max_diff={max_diff}"
