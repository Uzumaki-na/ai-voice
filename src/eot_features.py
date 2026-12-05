"""Zero-PyTorch Whisper log-mel feature extractor for smart-turn-v3.2-cpu.onnx.

Matches HuggingFace `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)`
with left-padding to 8 seconds (128,000 samples at 16 kHz) -> (1, 80, 800) float32.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
CHUNK_LENGTH = 8
N_SAMPLES = SAMPLE_RATE * CHUNK_LENGTH  # 128,000
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80
NB_MAX_FRAMES = N_SAMPLES // HOP_LENGTH  # 800


def _hertz_to_mel(freq: np.ndarray | float) -> np.ndarray | float:
    """Slaney mel scale (matches transformers.audio_utils.mel_filter_bank)."""
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    if isinstance(freq, np.ndarray):
        mels = 3.0 * freq / 200.0
        mask = freq >= min_log_hertz
        mels[mask] = min_log_mel + np.log(freq[mask] / min_log_hertz) * logstep
        return mels
    if freq >= min_log_hertz:
        return min_log_mel + float(np.log(freq / min_log_hertz)) * logstep
    return 3.0 * freq / 200.0


def _mel_to_hertz(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freq = 200.0 * mels / 3.0
    mask = mels >= min_log_mel
    freq[mask] = min_log_hertz * np.exp(logstep * (mels[mask] - min_log_mel))
    return freq


def _build_mel_filters(
    num_frequency_bins: int = N_FFT // 2 + 1,
    num_mel_filters: int = N_MELS,
    min_frequency: float = 0.0,
    max_frequency: float = 8000.0,
    sampling_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Build Slaney-normalized mel filterbank of shape (201, 80)."""
    fft_freqs = np.linspace(0, sampling_rate // 2, num_frequency_bins)
    mel_min = _hertz_to_mel(min_frequency)
    mel_max = _hertz_to_mel(max_frequency)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hertz(mel_freqs)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(0.0, np.minimum(down_slopes, up_slopes))

    # Slaney area normalization
    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    mel_filters *= np.expand_dims(enorm, 0)
    return mel_filters.astype(np.float64)


_MEL_FILTERS = _build_mel_filters()
_HANN_WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float64)


def prepare_eot_waveform(audio: np.ndarray) -> np.ndarray:
    """Truncate to trailing 8s or left-pad with zeros, then apply zero-mean unit-var norm."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size > N_SAMPLES:
        x = x[-N_SAMPLES:]
    elif x.size < N_SAMPLES:
        pad = N_SAMPLES - x.size
        x = np.pad(x, (pad, 0), mode="constant", constant_values=0.0)

    mean = float(x.mean())
    var = float(x.var())
    return ((x - mean) / np.sqrt(var + 1e-7)).astype(np.float32)


def extract_eot_features(audio: np.ndarray) -> np.ndarray:
    """Compute (1, 80, 800) float32 log-mel spectrogram matching WhisperFeatureExtractor."""
    normed = prepare_eot_waveform(audio).astype(np.float64)

    # Reflect-pad by n_fft // 2 on both sides (matches np.pad(..., mode='reflect'))
    pad_len = N_FFT // 2
    padded = np.pad(normed, (pad_len, pad_len), mode="reflect")

    # Strided framing for STFT: 801 frames, drop last -> 800 frames
    n_frames = 1 + (padded.size - N_FFT) // HOP_LENGTH
    shape = (n_frames, N_FFT)
    strides = (padded.strides[0] * HOP_LENGTH, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(padded, shape=shape, strides=strides)

    windowed = frames * _HANN_WINDOW
    stft = np.fft.rfft(windowed, axis=1)
    # Drop the last frame (801 -> 800) to match WhisperFeatureExtractor
    magnitudes = (np.abs(stft[:-1]) ** 2).T  # (201, 800)

    mel_spec = _MEL_FILTERS.T @ magnitudes  # (80, 800)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[np.newaxis, :, :].astype(np.float32)
