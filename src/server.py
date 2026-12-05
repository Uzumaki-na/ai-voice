"""FastAPI WebSocket server for the local Voice AI engine (Stage 1 Core)."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import psutil
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.audio_buffers import DualAudioBuffers, VadRingAccumulator
from src.protocol import BinaryAudioFrame, BinaryMsgType, FrameFlags
from src.tts import PiperTTS
from src.vad import SileroVAD

STATIC_DIR = Path("static")

app = FastAPI(title="Local Real-Time Voice AI Engine", version="0.1.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_vad_model_path = Path(os.getenv("VAD_MODEL_PATH", "models/vad/silero_vad.onnx"))
_tts_model_path = Path(os.getenv("PIPER_MODEL_PATH", "models/piper/en_US-lessac-medium.onnx"))

_shared_tts: PiperTTS | None = None


def get_tts() -> PiperTTS:
    global _shared_tts
    if _shared_tts is None:
        _shared_tts = PiperTTS(_tts_model_path)
    return _shared_tts


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, object]:
    proc = psutil.Process(os.getpid())
    return {
        "status": "ok",
        "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "vad_model": str(_vad_model_path),
        "tts_model": str(_tts_model_path),
    }


@app.get("/api/tts/test")
async def tts_test(text: str = "I can help with that right away.") -> dict[str, object]:
    tts = get_tts()
    res = await asyncio.to_thread(tts.synthesize, text)
    return {
        "text": text,
        "synth_ms": round(res.synth_ms, 2),
        "duration_ms": round(res.duration_ms, 1),
        "sample_rate": res.sample_rate,
        "num_samples": res.num_samples,
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    vad = SileroVAD(_vad_model_path)
    ring = VadRingAccumulator()
    buffers = DualAudioBuffers()
    turn_id = 0
    chunk_id = 0

    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message and message["text"] is not None:
                payload = json.loads(message["text"])
                msg_type = payload.get("type")
                if msg_type == "PING":
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "PONG",
                                "seq": payload.get("seq", 0),
                                "client_ts_ms": payload.get("client_ts_ms", 0),
                                "server_ts_ms": time.time() * 1000.0,
                            }
                        )
                    )
                elif msg_type == "CLOCK_OFFSET":
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "CLOCK_SYNCED",
                                "clock_offset_ms": payload.get("clock_offset_ms", 0.0),
                                "rtt_ms": payload.get("rtt_ms", 0.0),
                            }
                        )
                    )
                elif msg_type == "DEMO_TTS":
                    turn_id += 1
                    chunk_id += 1
                    text = payload.get("text", "Hello. Local voice engine online and calibrated.")
                    tts = get_tts()
                    res = await asyncio.to_thread(tts.synthesize, text)
                    frame = BinaryAudioFrame(
                        msg_type=BinaryMsgType.TTS_AUDIO,
                        turn_id=turn_id,
                        chunk_id=chunk_id,
                        sample_rate_hz=res.sample_rate,
                        flags=FrameFlags.END_OF_CHUNK | FrameFlags.END_OF_TURN,
                        pcm_bytes=res.pcm_bytes,
                    )
                    await ws.send_bytes(frame.pack())
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "WATERFALL_TELEMETRY",
                                "turn_id": turn_id,
                                "text": text,
                                "stages": {
                                    "vad_gate_ms": 200.0,
                                    "eot_ms": 0.0,
                                    "stt_ms": 0.0,
                                    "llm_ttft_ms": 0.0,
                                    "tts_ms": round(res.synth_ms, 2),
                                    "audio_duration_ms": round(res.duration_ms, 1),
                                },
                            }
                        )
                    )
                elif msg_type == "RESET_BUFFERS":
                    ring.reset()
                    buffers.clear()
                    vad.reset()

            elif "bytes" in message and message["bytes"] is not None:
                t_in = time.perf_counter()
                frame = BinaryAudioFrame.unpack(message["bytes"])
                if frame.msg_type != BinaryMsgType.MIC_AUDIO:
                    continue
                vad_frames = ring.push_int16(frame.pcm_bytes)
                last_prob = 0.0
                speech_detected = False
                for vf in vad_frames:
                    buffers.append(vf)
                    is_sp, prob = vad.is_speech(vf)
                    last_prob = prob
                    speech_detected = speech_detected or is_sp
                overhead_ms = (time.perf_counter() - t_in) * 1000.0
                if vad_frames:
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "VAD_TELEMETRY",
                                "prob": round(last_prob, 3),
                                "speech": speech_detected,
                                "stt_samples": buffers.stt_samples,
                                "eot_samples": buffers.eot_samples,
                                "overhead_ms": round(overhead_ms, 3),
                            }
                        )
                    )
    except WebSocketDisconnect:
        pass
