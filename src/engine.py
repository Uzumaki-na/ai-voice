"""Async session orchestrator tying together FSM, parallel EOT/STT, LLM SSE, and TTS."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.audio_buffers import DualAudioBuffers, VadRingAccumulator
from src.chunker import ClauseChunker
from src.eot import SmartTurnEOT
from src.fsm import (
    PLAYBACK_STOPPED_TIMEOUT_MS,
    EngineState,
    FSMAction,
    SentTTSChunk,
    VoiceFSM,
)
from src.llm import LlamaServerClient
from src.protocol import BinaryAudioFrame, BinaryMsgType, FrameFlags
from src.stt import WhisperSTT
from src.tts import PiperTTS
from src.vad import SileroVAD


@dataclass(slots=True)
class TurnMetrics:
    turn_id: int
    t_speech_end_utc_ms: float = 0.0
    vad_gate_ms: float = 200.0
    eot_ms: float = 0.0
    stt_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    tts_first_ms: float = 0.0
    cancel_drain_ms: float = 0.0
    overhead_ms: float = 0.0
    barge_in_path: str = "NONE"


class VoiceSessionEngine:
    """Full-duplex per-WebSocket session engine."""

    def __init__(
        self,
        send_text,
        send_bytes,
        vad: SileroVAD,
        eot: SmartTurnEOT,
        stt: WhisperSTT,
        llm: LlamaServerClient,
        tts: PiperTTS,
        system_prompt: str = (
            "You are a concise, helpful local voice assistant. "
            "Reply in 1 to 2 short spoken sentences."
        ),
    ) -> None:
        self._send_text = send_text
        self._send_bytes = send_bytes
        self.vad = vad
        self.eot = eot
        self.stt = stt
        self.llm = llm
        self.tts = tts

        self.fsm = VoiceFSM()
        self.ring = VadRingAccumulator()
        self.buffers = DualAudioBuffers()
        self.chunker = ClauseChunker()
        self.history: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

        self._active_turn_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._phantom_timeout_task: asyncio.Task[None] | None = None
        self._recent_tts_clauses: deque[str] = deque(maxlen=4)
        self._barge_in_audio: list[np.ndarray] = []
        self._pending_assistant_reply: dict[int, str] = {}
        self._pending_path_b_turn: tuple[int, str] | None = None
        self._metrics: TurnMetrics | None = None
        self._chunk_seq: int = 0
        self._last_cancel_drain_ms: float = 0.0

    @staticmethod
    def now_ms() -> float:
        return time.monotonic() * 1000.0

    async def send_json(self, payload: dict[str, object]) -> None:
        await self._send_text(json.dumps(payload))

    async def handle_binary_frame(self, raw: bytes) -> None:
        t0 = time.perf_counter()
        frame = BinaryAudioFrame.unpack(raw)
        if frame.msg_type != BinaryMsgType.MIC_AUDIO:
            return
        if not self.fsm.can_accept_client_audio():
            return

        vad_frames = self.ring.push_int16(frame.pcm_bytes)
        last_prob = 0.0
        speech_any = False

        for vf in vad_frames:
            is_sp, prob = self.vad.is_speech(vf)
            if self.fsm.state == EngineState.SPEAKING:
                is_sp = prob >= 0.65
            last_prob = prob
            speech_any = speech_any or is_sp

            if self.fsm.state in (EngineState.IDLE, EngineState.LISTENING, EngineState.TRANSCRIBING):
                if self.fsm.state != EngineState.IDLE or is_sp:
                    self.buffers.append(vf)
            elif self.fsm.state in (EngineState.SPEAKING, EngineState.THINKING):
                if is_sp or self._barge_in_audio:
                    self._barge_in_audio.append(vf)

            actions = self.fsm.on_vad_frame(is_sp, self.now_ms())
            for act in actions:
                await self._dispatch_action(act)

        overhead_ms = (time.perf_counter() - t0) * 1000.0
        if self._metrics is not None:
            self._metrics.overhead_ms = max(self._metrics.overhead_ms, overhead_ms)

        if vad_frames:
            await self.send_json(
                {
                    "type": "VAD_TELEMETRY",
                    "state": self.fsm.state.value,
                    "turn_id": self.fsm.current_turn_id,
                    "prob": round(last_prob, 3),
                    "speech": speech_any,
                    "stt_samples": self.buffers.stt_samples,
                    "eot_samples": self.buffers.eot_samples,
                    "overhead_ms": round(overhead_ms, 3),
                }
            )

    async def handle_control_message(self, payload: dict[str, object]) -> None:
        msg_type = payload.get("type")
        if msg_type == "PING":
            await self.send_json(
                {
                    "type": "PONG",
                    "seq": payload.get("seq", 0),
                    "client_ts_ms": payload.get("client_ts_ms", 0),
                    "server_ts_ms": time.time() * 1000.0,
                }
            )
        elif msg_type == "CLOCK_OFFSET":
            await self.send_json(
                {
                    "type": "CLOCK_SYNCED",
                    "clock_offset_ms": payload.get("clock_offset_ms", 0.0),
                    "rtt_ms": payload.get("rtt_ms", 0.0),
                }
            )
        elif msg_type == "PLAYBACK_DONE":
            turn_id = int(payload.get("turn_id", -1))
            actions = self.fsm.on_playback_done(turn_id)
            for act in actions:
                await self._dispatch_action(act)
        elif msg_type == "PLAYBACK_STOPPED":
            turn_id = int(payload.get("turn_id", -1))
            if not self.fsm.can_accept_playback_stopped(turn_id):
                return
            if self._phantom_timeout_task and not self._phantom_timeout_task.done():
                self._phantom_timeout_task.cancel()
            chunk_id = payload.get("chunk_id")
            played_samples = payload.get("played_samples")
            await self._finalize_phantom_and_maybe_dispatch(
                turn_id=turn_id,
                chunk_id=int(chunk_id) if chunk_id is not None else None,
                played_samples=int(played_samples) if played_samples is not None else None,
            )
        elif msg_type == "DEMO_TTS":
            turn_id = self.fsm.current_turn_id + 1
            self.fsm.current_turn_id = turn_id
            text = str(payload.get("text", "Local voice engine online and calibrated."))
            t_start_utc = time.time() * 1000.0
            res = await asyncio.to_thread(self.tts.synthesize, text)
            self._chunk_seq += 1
            frame = BinaryAudioFrame(
                msg_type=BinaryMsgType.TTS_AUDIO,
                turn_id=turn_id,
                chunk_id=self._chunk_seq,
                sample_rate_hz=res.sample_rate,
                flags=FrameFlags.END_OF_CHUNK | FrameFlags.END_OF_TURN,
                pcm_bytes=res.pcm_bytes,
            )
            # Emit WATERFALL_TELEMETRY before TTS_AUDIO so client M2E calculation has t_speech_end_utc_ms
            await self.send_json(
                {
                    "type": "WATERFALL_TELEMETRY",
                    "turn_id": turn_id,
                    "t_speech_end_utc_ms": t_start_utc,
                    "text": text,
                    "stages": {
                        "vad_gate_ms": 0.0,
                        "eot_ms": 0.0,
                        "stt_ms": 0.0,
                        "llm_ttft_ms": 0.0,
                        "tts_ms": round(res.synth_ms, 2),
                        "audio_duration_ms": round(res.duration_ms, 1),
                    },
                    "cancel_drain_ms": round(self._last_cancel_drain_ms, 2),
                }
            )
            await self._send_bytes(frame.pack())
        elif msg_type in ("RESET_BUFFERS", "RESET_SESSION"):
            self.ring.reset()
            self.buffers.clear()
            self.vad.reset()
            self._barge_in_audio.clear()
            self.fsm.reset_from_error()
            await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, "turn_id": self.fsm.current_turn_id})

    async def _finalize_phantom_and_maybe_dispatch(
        self,
        turn_id: int,
        chunk_id: int | None,
        played_samples: int | None,
    ) -> None:
        self._pending_assistant_reply.pop(turn_id, None)
        text = self.fsm.resolve_phantom_context(
            turn_id=turn_id,
            chunk_id=chunk_id,
            played_samples=played_samples,
            now_ms=self.now_ms(),
        )
        if text:
            self._commit_assistant_turn(text)
            await self.send_json({"type": "PHANTOM_CONTEXT", "turn_id": turn_id, "text": text})
        pending = self._pending_path_b_turn
        if pending is not None:
            self._pending_path_b_turn = None
            new_turn_id, transcript = pending
            self.fsm.state = EngineState.THINKING
            if self._metrics is not None:
                self._metrics.t_speech_end_utc_ms = time.time() * 1000.0
            await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, "turn_id": new_turn_id})
            self._active_turn_task = asyncio.create_task(self._run_llm_tts(new_turn_id, transcript))

    async def _dispatch_action(self, act: FSMAction) -> None:
        kind = act.kind
        if kind == "STATE_CHANGED":
            self._metrics = TurnMetrics(turn_id=int(act.payload["turn_id"]))
            await self.send_json({"type": "STATE_UPDATE", **act.payload})
        elif kind == "START_EOT_AND_STT":
            turn_id = int(act.payload["turn_id"])
            if self._metrics is None or self._metrics.turn_id != turn_id:
                self._metrics = TurnMetrics(turn_id=turn_id)
            self._metrics.t_speech_end_utc_ms = time.time() * 1000.0
            await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, "turn_id": turn_id})
            self._active_turn_task = asyncio.create_task(self._run_eot_and_stt(turn_id))
        elif kind == "START_LLM_FROM_CACHED_STT":
            turn_id = int(act.payload["turn_id"])
            if self._metrics is None or self._metrics.turn_id != turn_id:
                self._metrics = TurnMetrics(turn_id=turn_id)
            self._metrics.t_speech_end_utc_ms = time.time() * 1000.0
            transcript = str(act.payload["transcript"])
            await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, "turn_id": turn_id})
            self._active_turn_task = asyncio.create_task(self._run_llm_tts(turn_id, transcript))
        elif kind == "CANCEL_TRANSCRIBING":
            await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, **act.payload})
        elif kind == "CANCEL_THINKING":
            self.buffers.clear()
            for vf in self._barge_in_audio:
                self.buffers.append(vf)
            self._barge_in_audio.clear()
            await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, **act.payload})
        elif kind == "DUCK_AUDIO":
            await self.send_json({"type": "DUCK_AUDIO", **act.payload})
        elif kind == "RESUME_AUDIO":
            self._barge_in_audio.clear()
            await self.send_json({"type": "RESUME_AUDIO", **act.payload})
        elif kind == "RUN_PATH_B_STT":
            turn_id = int(act.payload["turn_id"])
            asyncio.create_task(self._run_path_b_stt(turn_id))
        elif kind == "CLEAR_BUFFER":
            path = str(act.payload.get("path", "PATH_A"))
            new_turn_id = int(act.payload["new_turn_id"])
            interrupted_turn_id = int(act.payload["interrupted_turn_id"])
            transcript = str(act.payload.get("transcript", "")).strip()

            self._metrics = TurnMetrics(turn_id=new_turn_id, barge_in_path=path)
            self.buffers.clear()

            if path == "PATH_A":
                for vf in self._barge_in_audio:
                    self.buffers.append(vf)
                self._barge_in_audio.clear()
            else:
                self._barge_in_audio.clear()
                if transcript:
                    self._pending_path_b_turn = (new_turn_id, transcript)

            await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, "turn_id": new_turn_id})
            await self.send_json({"type": "CLEAR_BUFFER", **act.payload})
            self._schedule_phantom_timeout(interrupted_turn_id)
        elif kind in ("TURN_COMPLETE", "WATCHDOG_IDLE"):
            turn_id = int(act.payload.get("turn_id", self.fsm.current_turn_id))
            full_reply = self._pending_assistant_reply.pop(turn_id, None)
            if full_reply:
                self._commit_assistant_turn(full_reply)
            self._barge_in_audio.clear()
            await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, **act.payload})

    async def _run_eot_and_stt(self, turn_id: int) -> None:
        try:
            cancel_ev = self.fsm.cancel_event
            stt_audio = self.buffers.get_stt_audio()
            eot_audio = self.buffers.get_eot_audio()

            eot_task = asyncio.to_thread(self.eot.predict, eot_audio)
            stt_task = self.stt.transcribe(stt_audio, cancel_event=cancel_ev)
            eot_res, stt_res = await asyncio.gather(eot_task, stt_task)

            if stt_res.cancelled:
                self._last_cancel_drain_ms = stt_res.cancel_drain_ms
                return

            if self._metrics is not None and self._metrics.turn_id == turn_id:
                self._metrics.eot_ms = round(eot_res.infer_ms, 2)
                self._metrics.stt_ms = round(stt_res.infer_ms, 2)

            actions = self.fsm.on_eot_stt_result(
                turn_id=turn_id,
                eot_complete=eot_res.is_complete,
                transcript=stt_res.text,
                now_ms=self.now_ms(),
            )
            for act in actions:
                if act.kind == "START_LLM":
                    await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, "turn_id": turn_id})
                    await self._run_llm_tts(turn_id, str(act.payload["transcript"]))
                else:
                    await self.send_json({"type": "STATE_UPDATE", "state": self.fsm.state.value, "turn_id": turn_id})
                    await self.send_json({"type": act.kind, **act.payload})
        except Exception as exc:
            self.fsm.state = EngineState.ERROR
            await self.send_json({"type": "ERROR", "detail": f"STT/EOT error: {exc}"})

    async def _run_path_b_stt(self, turn_id: int) -> None:
        try:
            clip = np.concatenate(self._barge_in_audio) if self._barge_in_audio else np.empty(0, dtype=np.float32)
            self._barge_in_audio.clear()
            if clip.size == 0:
                transcript = ""
            else:
                res = await self.stt.transcribe(clip, cancel_event=None)
                transcript = res.text
            recent_tts = " ".join(self._recent_tts_clauses)
            actions = self.fsm.on_path_b_stt_result(
                turn_id=turn_id,
                transcript=transcript,
                recent_tts_text=recent_tts,
                now_ms=self.now_ms(),
            )
            for act in actions:
                await self._dispatch_action(act)
        except Exception as exc:
            self.fsm.state = EngineState.ERROR
            await self.send_json({"type": "ERROR", "detail": f"Path B STT error: {exc}"})

    async def _tts_consumer(
        self,
        turn_id: int,
        tts_queue: asyncio.Queue[tuple[int, str, bool] | None],
    ) -> None:
        cancel_ev = self.fsm.cancel_event
        while True:
            item = await tts_queue.get()
            if item is None:
                tts_queue.task_done()
                break
            item_turn_id, clause, is_last = item
            try:
                if not self.fsm.should_drop_bot_output(item_turn_id) and not cancel_ev.is_set():
                    await self._synthesize_and_send(item_turn_id, clause, is_last=is_last)
            finally:
                tts_queue.task_done()

    async def _run_llm_tts(self, turn_id: int, transcript: str) -> None:
        if not transcript.strip():
            self.fsm.state = EngineState.IDLE
            await self.send_json({"type": "STATE_UPDATE", "state": "IDLE", "turn_id": turn_id})
            return

        self.buffers.clear()
        self.history.append({"role": "user", "content": transcript})
        await self.send_json({"type": "USER_TRANSCRIPT", "turn_id": turn_id, "text": transcript})

        self.chunker.reset()
        self._recent_tts_clauses.clear()
        full_reply_parts: list[str] = []
        cancel_ev = self.fsm.cancel_event
        tts_queue: asyncio.Queue[tuple[int, str, bool] | None] = asyncio.Queue(maxsize=16)
        tts_worker = asyncio.create_task(self._tts_consumer(turn_id, tts_queue))

        try:
            async for tok in self.llm.stream_chat(self.history, cancel_check=cancel_ev.is_set):
                if self.fsm.should_drop_bot_output(turn_id) or cancel_ev.is_set():
                    return
                if tok.is_first and tok.ttft_ms is not None and self._metrics is not None and self._metrics.turn_id == turn_id:
                    self._metrics.llm_ttft_ms = round(tok.ttft_ms, 2)
                for clause in self.chunker.push(tok.token):
                    full_reply_parts.append(clause)
                    await tts_queue.put((turn_id, clause, False))

            if not cancel_ev.is_set() and not self.fsm.should_drop_bot_output(turn_id):
                for clause in self.chunker.flush():
                    full_reply_parts.append(clause)
                    await tts_queue.put((turn_id, clause, True))

            await tts_queue.put(None)
            await tts_worker

            if cancel_ev.is_set() or self.fsm.should_drop_bot_output(turn_id):
                return

            if full_reply_parts:
                self._pending_assistant_reply[turn_id] = " ".join(full_reply_parts)
                self._schedule_speaking_watchdog()
            else:
                self.fsm.state = EngineState.IDLE
                await self.send_json({"type": "STATE_UPDATE", "state": "IDLE", "turn_id": turn_id})
        except Exception as exc:
            self.fsm.state = EngineState.ERROR
            if self._metrics is not None and self._metrics.turn_id == turn_id:
                await self.send_json(
                    {
                        "type": "WATERFALL_TELEMETRY",
                        "turn_id": turn_id,
                        "t_speech_end_utc_ms": self._metrics.t_speech_end_utc_ms,
                        "text": "",
                        "stages": {
                            "vad_gate_ms": self._metrics.vad_gate_ms,
                            "eot_ms": self._metrics.eot_ms,
                            "stt_ms": self._metrics.stt_ms,
                            "llm_ttft_ms": 0.0,
                            "tts_ms": 0.0,
                        },
                        "cancel_drain_ms": round(self._last_cancel_drain_ms, 2),
                        "barge_in_path": self._metrics.barge_in_path,
                    }
                )
            await self.send_json(
                {
                    "type": "ERROR",
                    "detail": f"LLM server unreachable at {self.llm.base_url} ({exc})",
                }
            )
        finally:
            if not tts_worker.done():
                tts_worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await tts_worker

    async def _synthesize_and_send(self, turn_id: int, clause: str, is_last: bool) -> None:
        if self.fsm.should_drop_bot_output(turn_id) or self.fsm.cancel_event.is_set():
            return
        res = await asyncio.to_thread(self.tts.synthesize, clause)
        if self.fsm.should_drop_bot_output(turn_id) or self.fsm.cancel_event.is_set():
            return

        self._chunk_seq += 1
        cid = self._chunk_seq
        self._recent_tts_clauses.append(clause)
        self.fsm.on_tts_chunk_dispatched(
            SentTTSChunk(
                chunk_id=cid,
                text_clause=clause,
                num_samples=res.num_samples,
                sample_rate=res.sample_rate,
                sent_at_ms=self.now_ms(),
                turn_id=turn_id,
            ),
            now_ms=self.now_ms(),
        )
        flags = FrameFlags.END_OF_CHUNK | (FrameFlags.END_OF_TURN if is_last else FrameFlags.NONE)
        frame = BinaryAudioFrame(
            msg_type=BinaryMsgType.TTS_AUDIO,
            turn_id=turn_id,
            chunk_id=cid,
            sample_rate_hz=res.sample_rate,
            flags=flags,
            pcm_bytes=res.pcm_bytes,
        )
        if self._metrics is not None and self._metrics.turn_id == turn_id and self._metrics.tts_first_ms == 0.0:
            self._metrics.tts_first_ms = round(res.synth_ms, 2)
            await self.send_json(
                {
                    "type": "WATERFALL_TELEMETRY",
                    "turn_id": turn_id,
                    "t_speech_end_utc_ms": self._metrics.t_speech_end_utc_ms,
                    "text": clause,
                    "stages": {
                        "vad_gate_ms": self._metrics.vad_gate_ms,
                        "eot_ms": self._metrics.eot_ms,
                        "stt_ms": self._metrics.stt_ms,
                        "llm_ttft_ms": self._metrics.llm_ttft_ms,
                        "tts_ms": self._metrics.tts_first_ms,
                    },
                    "cancel_drain_ms": round(self._last_cancel_drain_ms, 2),
                    "barge_in_path": self._metrics.barge_in_path,
                }
            )
        await self._send_bytes(frame.pack())

    def _schedule_phantom_timeout(self, interrupted_turn_id: int) -> None:
        async def _timeout() -> None:
            await asyncio.sleep(PLAYBACK_STOPPED_TIMEOUT_MS / 1000.0)
            await self._finalize_phantom_and_maybe_dispatch(interrupted_turn_id, None, None)

        self._phantom_timeout_task = asyncio.create_task(_timeout())

    def _schedule_speaking_watchdog(self) -> None:
        async def _watch() -> None:
            while self.fsm.state == EngineState.SPEAKING:
                await asyncio.sleep(0.1)
                for act in self.fsm.check_speaking_watchdog(self.now_ms()):
                    await self._dispatch_action(act)

        if self._watchdog_task and not self._watchdog_task.done():
            self._watchdog_task.cancel()
        self._watchdog_task = asyncio.create_task(_watch())

    def _commit_assistant_turn(self, text: str) -> None:
        self.history.append({"role": "assistant", "content": text})

    async def close(self) -> None:
        self.fsm.close()
        for t in (self._active_turn_task, self._watchdog_task, self._phantom_timeout_task):
            if t and not t.done():
                t.cancel()
