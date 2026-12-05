"""Audio framing, 320->512 sample ring buffer, and dual STT/EOT buffers."""

from __future__ import annotations

import numpy as np

SAMPLE_RATE_HZ = 16000
CLIENT_CHUNK_SAMPLES = 320  # 20 ms @ 16 kHz
VAD_FRAME_SAMPLES = 512     # 32 ms @ 16 kHz
MAX_STT_SECONDS = 60
MAX_STT_SAMPLES = SAMPLE_RATE_HZ * MAX_STT_SECONDS  # 960,000 samples
EOT_WINDOW_SECONDS = 8
EOT_WINDOW_SAMPLES = SAMPLE_RATE_HZ * EOT_WINDOW_SECONDS  # 128,000 samples


class VadRingAccumulator:
    """Accumulates arbitrary PCM chunks (e.g. 320 samples) into exact 512-sample VAD frames."""

    def __init__(self, frame_samples: int = VAD_FRAME_SAMPLES) -> None:
        self.frame_samples = frame_samples
        self._pending = np.empty(0, dtype=np.float32)

    def push_int16(self, pcm_bytes: bytes) -> list[np.ndarray]:
        if not pcm_bytes:
            return []
        samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        return self.push_float32(samples)

    def push_float32(self, samples: np.ndarray) -> list[np.ndarray]:
        if samples.size == 0:
            return []
        if self._pending.size:
            combined = np.concatenate((self._pending, samples))
        else:
            combined = samples
        frames: list[np.ndarray] = []
        offset = 0
        total = combined.size
        while offset + self.frame_samples <= total:
            frames.append(combined[offset : offset + self.frame_samples])
            offset += self.frame_samples
        self._pending = combined[offset:].copy()
        return frames

    def reset(self) -> None:
        self._pending = np.empty(0, dtype=np.float32)


class DualAudioBuffers:
    """Maintains both the 60s full-turn STT buffer and the rolling 8s EOT window."""

    def __init__(
        self,
        max_stt_samples: int = MAX_STT_SAMPLES,
        eot_window_samples: int = EOT_WINDOW_SAMPLES,
    ) -> None:
        self.max_stt_samples = max_stt_samples
        self.eot_window_samples = eot_window_samples
        self._stt_chunks: list[np.ndarray] = []
        self._stt_len = 0
        self._eot_buf = np.zeros(0, dtype=np.float32)

    @property
    def stt_samples(self) -> int:
        return self._stt_len

    @property
    def eot_samples(self) -> int:
        return int(self._eot_buf.size)

    def append(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        # 1. Full-turn STT buffer (hard-capped at 60s = 960,000 samples)
        remaining = self.max_stt_samples - self._stt_len
        if remaining > 0:
            slice_for_stt = samples[:remaining]
            self._stt_chunks.append(slice_for_stt.copy())
            self._stt_len += int(slice_for_stt.size)

        # 2. Rolling 8s EOT window (128,000 samples)
        if samples.size >= self.eot_window_samples:
            self._eot_buf = samples[-self.eot_window_samples :].copy()
        else:
            combined = np.concatenate((self._eot_buf, samples)) if self._eot_buf.size else samples
            if combined.size > self.eot_window_samples:
                self._eot_buf = combined[-self.eot_window_samples :].copy()
            else:
                self._eot_buf = combined.copy()

    def get_stt_audio(self) -> np.ndarray:
        if not self._stt_chunks:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(self._stt_chunks)

    def get_eot_audio(self) -> np.ndarray:
        return self._eot_buf.copy()

    def clear(self) -> None:
        self._stt_chunks.clear()
        self._stt_len = 0
        self._eot_buf = np.zeros(0, dtype=np.float32)
