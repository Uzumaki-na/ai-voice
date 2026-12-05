"""Pure, deterministic 5-state FSM, Path A/B barge-in, and Phantom Context engine."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from enum import Enum


class EngineState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    ERROR = "ERROR"
    CLOSED = "CLOSED"


BACKCHANNEL_ALLOWLIST = frozenset(
    {
        "yeah",
        "yes",
        "uh-huh",
        "uh huh",
        "mm-hmm",
        "mm hmm",
        "mhm",
        "okay",
        "ok",
        "right",
        "sure",
        "yep",
        "hmm",
    }
)

VAD_SILENCE_GATE_MS = 200.0
SUSTAINED_SPEECH_CANCEL_MS = 250.0
BARGE_IN_DUCK_MS = 64.0          # <= 100 ms from speech onset (2 x 32 ms frames)
BARGE_IN_PATH_A_MS = 600.0       # >= 600 ms -> immediate CLEAR_BUFFER (<= 700 ms hard stop)
FALLBACK_SILENCE_TIMERS_MS = (800.0, 1500.0, 2000.0)
WATCHDOG_MARGIN_MS = 500.0
PLAYBACK_STOPPED_TIMEOUT_MS = 100.0


def _normalize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def is_backchannel_or_echo(transcript: str, recent_tts_text: str) -> bool:
    """Return True if short burst is a backchannel or matches last 2s of TTS output."""
    cleaned = " ".join(_normalize_words(transcript))
    if not cleaned:
        return True
    if cleaned in BACKCHANNEL_ALLOWLIST:
        return True
    tts_words = set(_normalize_words(recent_tts_text))
    utt_words = _normalize_words(transcript)
    if utt_words and tts_words:
        overlap = sum(1 for w in utt_words if w in tts_words) / len(utt_words)
        if overlap >= 0.75:
            return True
    return False


@dataclass(frozen=True, slots=True)
class SentTTSChunk:
    chunk_id: int
    text_clause: str
    num_samples: int
    sample_rate: int
    sent_at_ms: float
    turn_id: int = 0

    @property
    def duration_ms(self) -> float:
        return (self.num_samples / self.sample_rate) * 1000.0 if self.sample_rate else 0.0


@dataclass(frozen=True, slots=True)
class FSMAction:
    kind: str
    payload: dict[str, object] = field(default_factory=dict)


class VoiceFSM:
    """Deterministic state machine for one full-duplex voice session."""

    def __init__(self) -> None:
        self.state: EngineState = EngineState.IDLE
        self.current_turn_id: int = 0
        self.cancel_event: threading.Event = threading.Event()

        # Timing trackers (in ms)
        self._speech_onset_ms: float | None = None
        self._silence_onset_ms: float | None = None
        self._barge_in_onset_ms: float | None = None
        self._barge_in_ducked: bool = False
        self._barge_in_silence_ms: float | None = None
        self._awaiting_path_b_stt: bool = False

        # Fallback EOT state
        self._cached_stt: str | None = None
        self._fallback_mode: bool = False
        self._fallback_stage_idx: int = 0
        self._turn_incomplete_count: int = 0

        # Speaking / Phantom Context tracking (keyed per turn_id)
        self._sent_chunks_by_turn: dict[int, dict[int, SentTTSChunk]] = {}
        self._chunk_order_by_turn: dict[int, list[int]] = {}
        self._finalized_turns: set[int] = set()
        self._total_sent_audio_ms: float = 0.0
        self._speaking_start_ms: float | None = None
        self._pending_interrupt_turn_id: int | None = None
        self._interrupt_requested_at_ms: float | None = None

    def should_drop_bot_output(self, frame_turn_id: int) -> bool:
        """Scoped strictly to bot output frames (LLM tokens, TTS chunks, server->client audio)."""
        return frame_turn_id != self.current_turn_id

    def can_accept_client_audio(self) -> bool:
        return self.state not in (EngineState.ERROR, EngineState.CLOSED)

    def can_accept_playback_stopped(self, turn_id: int) -> bool:
        """Explicitly allow PLAYBACK_STOPPED for current_turn_id or current_turn_id - 1 once."""
        if turn_id in self._finalized_turns:
            return False
        return turn_id in (self.current_turn_id, self.current_turn_id - 1)

    def reset_from_error(self) -> None:
        if self.state == EngineState.ERROR:
            self.state = EngineState.IDLE
            self._speech_onset_ms = None
            self._silence_onset_ms = None
            self._barge_in_onset_ms = None
            self._barge_in_silence_ms = None
            self._barge_in_ducked = False
            self._awaiting_path_b_stt = False
            self.new_cancel_event()

    def new_cancel_event(self) -> threading.Event:
        self.cancel_event = threading.Event()
        return self.cancel_event

    def on_vad_frame(self, is_speech: bool, now_ms: float) -> list[FSMAction]:
        actions: list[FSMAction] = []
        if self.state in (EngineState.ERROR, EngineState.CLOSED):
            return actions

        if self.state == EngineState.IDLE:
            if is_speech:
                self.state = EngineState.LISTENING
                self.current_turn_id += 1
                self.new_cancel_event()
                self._speech_onset_ms = now_ms
                self._silence_onset_ms = None
                self._cached_stt = None
                self._fallback_mode = False
                self._turn_incomplete_count = 0
                actions.append(FSMAction("STATE_CHANGED", {"state": self.state.value, "turn_id": self.current_turn_id}))
            return actions

        if self.state == EngineState.LISTENING:
            if is_speech:
                self._silence_onset_ms = None
                self._fallback_mode = False
                self._cached_stt = None
                if self._speech_onset_ms is None:
                    self._speech_onset_ms = now_ms
            else:
                self._speech_onset_ms = None
                if self._silence_onset_ms is None:
                    self._silence_onset_ms = now_ms
                silence_dur = now_ms - self._silence_onset_ms
                if self._fallback_mode and self._cached_stt is not None:
                    target_ms = FALLBACK_SILENCE_TIMERS_MS[
                        min(self._fallback_stage_idx, len(FALLBACK_SILENCE_TIMERS_MS) - 1)
                    ]
                    if silence_dur >= target_ms:
                        cached = self._cached_stt
                        self._cached_stt = None
                        self._fallback_mode = False
                        self._speech_onset_ms = None
                        self.state = EngineState.THINKING
                        actions.append(
                            FSMAction(
                                "START_LLM_FROM_CACHED_STT",
                                {"turn_id": self.current_turn_id, "transcript": cached, "fallback": True},
                            )
                        )
                elif silence_dur >= VAD_SILENCE_GATE_MS:
                    self.state = EngineState.TRANSCRIBING
                    self._speech_onset_ms = None
                    self.new_cancel_event()
                    actions.append(FSMAction("START_EOT_AND_STT", {"turn_id": self.current_turn_id}))
            return actions

        if self.state == EngineState.TRANSCRIBING:
            if is_speech:
                if self._speech_onset_ms is None:
                    self._speech_onset_ms = now_ms
                if (now_ms - self._speech_onset_ms) >= SUSTAINED_SPEECH_CANCEL_MS:
                    self.cancel_event.set()
                    self._cached_stt = None
                    self._fallback_mode = False
                    self._silence_onset_ms = None
                    self.state = EngineState.LISTENING
                    actions.append(FSMAction("CANCEL_TRANSCRIBING", {"turn_id": self.current_turn_id}))
            else:
                self._speech_onset_ms = None
            return actions

        if self.state == EngineState.THINKING:
            if is_speech:
                if self._speech_onset_ms is None:
                    self._speech_onset_ms = now_ms
                if (now_ms - self._speech_onset_ms) >= SUSTAINED_SPEECH_CANCEL_MS:
                    self.cancel_event.set()
                    self.current_turn_id += 1
                    self.new_cancel_event()
                    self._silence_onset_ms = None
                    self.state = EngineState.LISTENING
                    actions.append(FSMAction("CANCEL_THINKING", {"turn_id": self.current_turn_id}))
            else:
                self._speech_onset_ms = None
            return actions

        if self.state == EngineState.SPEAKING:
            if is_speech:
                self._barge_in_silence_ms = None
                if self._barge_in_onset_ms is None:
                    self._barge_in_onset_ms = now_ms
                    self._barge_in_ducked = False
                    self._awaiting_path_b_stt = False
                elapsed = now_ms - self._barge_in_onset_ms
                if not self._barge_in_ducked and elapsed >= BARGE_IN_DUCK_MS:
                    self._barge_in_ducked = True
                    actions.append(FSMAction("DUCK_AUDIO", {"turn_id": self.current_turn_id, "gain": 0.15}))
                # Path A: Sustained speech at t >= 600 ms -> immediate CLEAR_BUFFER without waiting for STT
                if elapsed >= BARGE_IN_PATH_A_MS:
                    actions.extend(self._trigger_clear_buffer(now_ms, path="PATH_A"))
            else:
                if self._barge_in_onset_ms is not None and not self._awaiting_path_b_stt:
                    if self._barge_in_silence_ms is None:
                        self._barge_in_silence_ms = now_ms
                    # Short burst ended < 600 ms -> Path B STT check
                    if (now_ms - self._barge_in_silence_ms) >= 64.0:
                        self._awaiting_path_b_stt = True
                        actions.append(
                            FSMAction(
                                "RUN_PATH_B_STT",
                                {
                                    "turn_id": self.current_turn_id,
                                    "onset_ms": self._barge_in_onset_ms,
                                    "end_ms": now_ms,
                                },
                            )
                        )
            return actions

        return actions

    def on_eot_stt_result(self, turn_id: int, eot_complete: bool, transcript: str, now_ms: float) -> list[FSMAction]:
        if turn_id != self.current_turn_id or self.state != EngineState.TRANSCRIBING:
            return []
        if eot_complete:
            self.state = EngineState.THINKING
            self._speech_onset_ms = None
            self._cached_stt = None
            self._fallback_mode = False
            return [FSMAction("START_LLM", {"turn_id": self.current_turn_id, "transcript": transcript})]
        # Incomplete: cache STT and return to LISTENING with fallback silence timers
        self._cached_stt = transcript
        self._fallback_stage_idx = min(self._turn_incomplete_count, len(FALLBACK_SILENCE_TIMERS_MS) - 1)
        self._turn_incomplete_count += 1
        self._fallback_mode = True
        self._silence_onset_ms = now_ms
        self._speech_onset_ms = None
        self.state = EngineState.LISTENING
        return [FSMAction("EOT_INCOMPLETE", {"turn_id": self.current_turn_id, "cached_stt": transcript})]

    def on_tts_chunk_dispatched(self, chunk: SentTTSChunk, now_ms: float) -> list[FSMAction]:
        effective_turn = chunk.turn_id if chunk.turn_id > 0 else self.current_turn_id
        if self.should_drop_bot_output(effective_turn):
            return []
        if self.state not in (EngineState.THINKING, EngineState.SPEAKING):
            return []
        if self.state == EngineState.THINKING:
            self.state = EngineState.SPEAKING
            self._speaking_start_ms = now_ms
            self._total_sent_audio_ms = 0.0
        turn_chunks = self._sent_chunks_by_turn.setdefault(effective_turn, {})
        turn_order = self._chunk_order_by_turn.setdefault(effective_turn, [])
        turn_chunks[chunk.chunk_id] = chunk
        turn_order.append(chunk.chunk_id)
        self._total_sent_audio_ms += chunk.duration_ms
        return []

    def on_path_b_stt_result(
        self,
        turn_id: int,
        transcript: str,
        recent_tts_text: str,
        now_ms: float,
    ) -> list[FSMAction]:
        if turn_id != self.current_turn_id or self.state != EngineState.SPEAKING:
            return []
        self._awaiting_path_b_stt = False
        self._barge_in_onset_ms = None
        self._barge_in_silence_ms = None
        self._barge_in_ducked = False
        if is_backchannel_or_echo(transcript, recent_tts_text):
            return [FSMAction("RESUME_AUDIO", {"turn_id": self.current_turn_id, "transcript": transcript})]
        return self._trigger_clear_buffer(now_ms, path="PATH_B", transcript=transcript)

    def _trigger_clear_buffer(self, now_ms: float, path: str, transcript: str = "") -> list[FSMAction]:
        interrupted_turn = self.current_turn_id
        self.cancel_event.set()
        self.current_turn_id += 1
        self.new_cancel_event()
        self._pending_interrupt_turn_id = interrupted_turn
        self._interrupt_requested_at_ms = now_ms
        self._barge_in_onset_ms = None
        self._barge_in_silence_ms = None
        self._barge_in_ducked = False
        self._awaiting_path_b_stt = False
        self._speech_onset_ms = now_ms
        self._silence_onset_ms = None
        self.state = EngineState.LISTENING
        return [
            FSMAction(
                "CLEAR_BUFFER",
                {
                    "interrupted_turn_id": interrupted_turn,
                    "new_turn_id": self.current_turn_id,
                    "path": path,
                    "transcript": transcript,
                },
            )
        ]

    def on_playback_done(self, turn_id: int) -> list[FSMAction]:
        if self.state == EngineState.SPEAKING and turn_id == self.current_turn_id:
            self.state = EngineState.IDLE
            self._barge_in_onset_ms = None
            return [FSMAction("TURN_COMPLETE", {"turn_id": turn_id})]
        return []

    def check_speaking_watchdog(self, now_ms: float) -> list[FSMAction]:
        if self.state != EngineState.SPEAKING or self._speaking_start_ms is None:
            return []
        if (now_ms - self._speaking_start_ms) >= (self._total_sent_audio_ms + WATCHDOG_MARGIN_MS):
            self.state = EngineState.IDLE
            return [FSMAction("WATCHDOG_IDLE", {"turn_id": self.current_turn_id})]
        return []

    def resolve_phantom_context(
        self,
        turn_id: int,
        chunk_id: int | None,
        played_samples: int | None,
        now_ms: float,
    ) -> str:
        """Commit completed chunks + proportional word prefix of interrupted chunk + [interrupted by user]."""
        if not self.can_accept_playback_stopped(turn_id):
            return ""
        self._finalized_turns.add(turn_id)
        turn_chunks = self._sent_chunks_by_turn.pop(turn_id, {})
        turn_order = self._chunk_order_by_turn.pop(turn_id, [])
        committed_parts: list[str] = []

        if chunk_id is not None and chunk_id in turn_chunks:
            for cid in turn_order:
                c = turn_chunks[cid]
                if cid < chunk_id:
                    committed_parts.append(c.text_clause)
                elif cid == chunk_id:
                    if played_samples is not None and c.num_samples > 0:
                        ratio = max(0.0, min(1.0, played_samples / c.num_samples))
                    else:
                        elapsed = max(0.0, now_ms - c.sent_at_ms)
                        ratio = max(0.0, min(1.0, elapsed / max(1.0, c.duration_ms)))
                    words = c.text_clause.split()
                    keep_n = int(round(len(words) * ratio))
                    if keep_n > 0:
                        committed_parts.append(" ".join(words[:keep_n]))
                    break
        else:
            # 100 ms timeout fallback: estimate from wall_time_since_chunk_sent
            for cid in turn_order:
                c = turn_chunks[cid]
                elapsed = max(0.0, now_ms - c.sent_at_ms)
                dur = max(1.0, c.duration_ms)
                if elapsed >= dur:
                    committed_parts.append(c.text_clause)
                else:
                    ratio = max(0.0, min(1.0, elapsed / dur))
                    words = c.text_clause.split()
                    keep_n = int(round(len(words) * ratio))
                    if keep_n > 0:
                        committed_parts.append(" ".join(words[:keep_n]))
                    break

        self._pending_interrupt_turn_id = None
        prefix = " ".join(p for p in committed_parts if p).strip()
        if prefix:
            return f"{prefix} [interrupted by user]"
        return "[interrupted by user]"

    def close(self) -> None:
        self.cancel_event.set()
        self.state = EngineState.CLOSED
