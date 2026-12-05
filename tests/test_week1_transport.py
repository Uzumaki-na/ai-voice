"""Week 1 transport, ring-buffer, dual-buffer, Silero VAD, and WebSocket tests."""

from __future__ import annotations

import json
import os

os.environ.setdefault("VOICE_PROFILE", "cpu")

import numpy as np
from fastapi.testclient import TestClient

from src.audio_buffers import (
    CLIENT_CHUNK_SAMPLES,
    EOT_WINDOW_SAMPLES,
    MAX_STT_SAMPLES,
    VAD_FRAME_SAMPLES,
    DualAudioBuffers,
    VadRingAccumulator,
)
from src.protocol import BinaryAudioFrame, BinaryMsgType, FrameFlags, HEADER_SIZE
from src.server import app
from src.vad import SileroVAD


def test_binary_frame_pack_unpack() -> None:
    payload = np.arange(320, dtype="<i2").tobytes()
    frame = BinaryAudioFrame(
        msg_type=BinaryMsgType.MIC_AUDIO,
        turn_id=7,
        chunk_id=42,
        sample_rate_hz=16000,
        flags=FrameFlags.END_OF_CHUNK,
        pcm_bytes=payload,
    )
    packed = frame.pack()
    assert len(packed) == HEADER_SIZE + len(payload)
    assert HEADER_SIZE == 12
    unpacked = BinaryAudioFrame.unpack(packed)
    assert unpacked == frame


def test_ring_accumulator_320_to_512() -> None:
    ring = VadRingAccumulator()
    chunk = (np.ones(CLIENT_CHUNK_SAMPLES, dtype=np.float32) * 0.25)
    pcm = (chunk * 32767.0).astype("<i2").tobytes()

    # Push 8 chunks of 320 samples = 2560 samples = exact 5 frames of 512 samples
    frames = []
    for _ in range(8):
        frames.extend(ring.push_int16(pcm))
    assert len(frames) == 5
    assert all(f.size == VAD_FRAME_SAMPLES for f in frames)


def test_dual_buffers_caps() -> None:
    buf = DualAudioBuffers(max_stt_samples=1000, eot_window_samples=400)
    buf.append(np.ones(600, dtype=np.float32))
    buf.append(np.ones(600, dtype=np.float32) * 2.0)
    assert buf.stt_samples == 1000
    assert buf.eot_samples == 400
    assert np.allclose(buf.get_eot_audio(), 2.0)

    # Verify default constants match PRD
    assert MAX_STT_SAMPLES == 16000 * 60
    assert EOT_WINDOW_SAMPLES == 16000 * 8


def test_silero_vad_inference() -> None:
    vad = SileroVAD()
    silence = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
    is_sp, prob = vad.is_speech(silence)
    assert 0.0 <= prob <= 1.0
    assert not is_sp


def test_websocket_clock_sync_and_vad_and_tts() -> None:
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "PING", "seq": 1, "client_ts_ms": 1000.0}))
        pong = json.loads(ws.receive_text())
        assert pong["type"] == "PONG"
        assert pong["seq"] == 1
        assert "server_ts_ms" in pong

        # Send two 320-sample frames (640 samples >= 512 VAD frame)
        pcm = np.zeros(320, dtype="<i2").tobytes()
        for seq in (1, 2):
            frame = BinaryAudioFrame(BinaryMsgType.MIC_AUDIO, 1, seq, 16000, 0, pcm)
            ws.send_bytes(frame.pack())
        tele = json.loads(ws.receive_text())
        assert tele["type"] == "VAD_TELEMETRY"
        assert tele["stt_samples"] == 0
        assert tele["overhead_ms"] < 50.0

        # Trigger DEMO_TTS (WATERFALL_TELEMETRY arrives before TTS_AUDIO)
        ws.send_text(json.dumps({"type": "DEMO_TTS", "text": "System ready."}))
        wf = json.loads(ws.receive_text())
        assert wf["type"] == "WATERFALL_TELEMETRY"
        assert wf["stages"]["tts_ms"] > 0
        tts_bytes = ws.receive_bytes()
        tts_frame = BinaryAudioFrame.unpack(tts_bytes)
        assert tts_frame.msg_type == BinaryMsgType.TTS_AUDIO
        assert len(tts_frame.pcm_bytes) > 0
