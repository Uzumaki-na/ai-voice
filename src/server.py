"""FastAPI WebSocket server for the local full-duplex Voice AI Engine."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.engine import VoiceSessionEngine
from src.eot import SmartTurnEOT
from src.features.simulator import router as sim_router
from src.llm import LlamaServerClient
from src.stt import DEFAULT_STT_MODEL_CPU, DEFAULT_STT_MODEL_GPU, WhisperSTT
from src.tts import PiperTTS
from src.vad import SileroVAD

STATIC_DIR = Path("static")

_profile = os.getenv("VOICE_PROFILE", "hybrid-gpu").lower()
_vad_model_path = Path(os.getenv("VAD_MODEL_PATH", "models/vad/silero_vad.onnx"))
_eot_model_path = Path(os.getenv("EOT_MODEL_PATH", "models/turn/smart-turn-v3.2-cpu.onnx"))
_tts_model_path = Path(os.getenv("PIPER_MODEL_PATH", "models/piper/en_US-lessac-medium.onnx"))
_llama_url = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080")

if _profile == "cpu":
    _stt_model_path = Path(os.getenv("STT_MODEL_PATH", str(DEFAULT_STT_MODEL_CPU)))
    _stt_device = os.getenv("STT_DEVICE", "cpu")
else:
    _stt_model_path = Path(os.getenv("STT_MODEL_PATH", str(DEFAULT_STT_MODEL_GPU)))
    _stt_device = os.getenv("STT_DEVICE", "cuda")

_shared_tts: PiperTTS | None = None
_shared_eot: SmartTurnEOT | None = None
_shared_stt: WhisperSTT | None = None
_shared_llm: LlamaServerClient | None = None


def get_tts() -> PiperTTS:
    global _shared_tts
    if _shared_tts is None:
        _shared_tts = PiperTTS(_tts_model_path)
    return _shared_tts


def get_eot() -> SmartTurnEOT:
    global _shared_eot
    if _shared_eot is None:
        _shared_eot = SmartTurnEOT(_eot_model_path)
    return _shared_eot


def get_stt() -> WhisperSTT:
    global _shared_stt
    if _shared_stt is None:
        _shared_stt = WhisperSTT(_stt_model_path, device=_stt_device, compute_type="int8")
    return _shared_stt


def get_llm() -> LlamaServerClient:
    global _shared_llm
    if _shared_llm is None:
        _shared_llm = LlamaServerClient(_llama_url)
    return _shared_llm


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(get_tts)
    await asyncio.to_thread(get_eot)
    await asyncio.to_thread(get_stt)
    yield
    if _shared_stt is not None:
        _shared_stt.close()
    if _shared_llm is not None:
        await _shared_llm.close()


app = FastAPI(title="Local Real-Time Voice AI Engine", version="0.2.0", lifespan=lifespan)
app.include_router(sim_router)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, object]:
    proc = psutil.Process(os.getpid())
    actual_stt = _shared_stt.actual_device if _shared_stt is not None else _stt_device
    return {
        "status": "ok",
        "profile": _profile,
        "rss_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "vad_model": str(_vad_model_path),
        "eot_model": str(_eot_model_path),
        "stt_model": str(_stt_model_path),
        "stt_device": actual_stt,
        "tts_model": str(_tts_model_path),
        "llama_server_url": _llama_url,
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    vad = await asyncio.to_thread(SileroVAD, _vad_model_path)
    eot = await asyncio.to_thread(get_eot)
    stt = await asyncio.to_thread(get_stt)
    tts = await asyncio.to_thread(get_tts)
    engine = VoiceSessionEngine(
        send_text=ws.send_text,
        send_bytes=ws.send_bytes,
        vad=vad,
        eot=eot,
        stt=stt,
        llm=get_llm(),
        tts=tts,
    )
    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            try:
                if "text" in message and message["text"] is not None:
                    payload = json.loads(message["text"])
                    if not isinstance(payload, dict):
                        raise ValueError("Control frame must be a JSON object")
                    await engine.handle_control_message(payload)
                elif "bytes" in message and message["bytes"] is not None:
                    await engine.handle_binary_frame(message["bytes"])
            except (json.JSONDecodeError, ValueError) as exc:
                await engine.send_json({"type": "ERROR", "detail": f"Malformed frame: {exc}"})
    except WebSocketDisconnect:
        pass
    finally:
        await engine.close()
