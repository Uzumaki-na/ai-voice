"""Formal property checks for VoiceFSM, DualAudioBuffers, and BinaryAudioFrame."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.audio_buffers import EOT_WINDOW_SAMPLES, MAX_STT_SAMPLES, DualAudioBuffers
from src.fsm import (
    BARGE_IN_PATH_A_MS,
    EngineState,
    SentTTSChunk,
    VoiceFSM,
)


def _speaking_fsm() -> VoiceFSM:
    fsm = VoiceFSM()
    fsm.on_vad_frame(True, 0.0)
    fsm.on_vad_frame(False, 50.0)
    fsm.on_vad_frame(False, 260.0)
    fsm.on_eot_stt_result(fsm.current_turn_id, True, "hello", 300.0)
    fsm.on_tts_chunk_dispatched(
        SentTTSChunk(1, "One two three four", 22050, 22050, 350.0), 350.0
    )
    return fsm


def check_state() -> None:
    fsm = VoiceFSM()
    assert fsm.state in set(EngineState)
    assert fsm.current_turn_id >= 0
    buf = DualAudioBuffers(max_stt_samples=MAX_STT_SAMPLES, eot_window_samples=EOT_WINDOW_SAMPLES)
    buf.append(np.ones(MAX_STT_SAMPLES + 5000, dtype=np.float32))
    assert buf.stt_samples <= MAX_STT_SAMPLES
    assert buf.eot_samples <= EOT_WINDOW_SAMPLES
    print("PASS state: bounded states, turn_id>=0, stt<=960000, eot<=128000")


def check_transitions() -> None:
    fsm = VoiceFSM()
    assert fsm.state == EngineState.IDLE
    fsm.on_vad_frame(True, 0.0)
    assert fsm.state == EngineState.LISTENING
    fsm.on_vad_frame(False, 50.0)
    fsm.on_vad_frame(False, 260.0)
    assert fsm.state == EngineState.TRANSCRIBING
    fsm.on_eot_stt_result(fsm.current_turn_id, False, "um", 300.0)
    assert fsm.state == EngineState.LISTENING
    fsm.on_vad_frame(False, 1150.0)
    assert fsm.state == EngineState.THINKING
    fsm.on_tts_chunk_dispatched(SentTTSChunk(1, "Hi there", 11025, 22050, 1200.0), 1200.0)
    assert fsm.state == EngineState.SPEAKING
    fsm.on_playback_done(fsm.current_turn_id)
    assert fsm.state == EngineState.IDLE
    print("PASS transitions: all 5 states and fallback EOT path verified")


def check_preconditions() -> None:
    fsm = _speaking_fsm()
    tid = fsm.current_turn_id
    # Bot output with wrong turn_id must be rejected
    assert fsm.should_drop_bot_output(tid - 1) is True
    assert fsm.should_drop_bot_output(tid) is False
    # Client PLAYBACK_STOPPED for current_turn_id - 1 must be accepted
    assert fsm.can_accept_playback_stopped(tid - 1) is True
    assert fsm.can_accept_playback_stopped(tid) is True
    assert fsm.can_accept_playback_stopped(tid - 2) is False
    fsm.close()
    assert fsm.can_accept_client_audio() is False
    print("PASS preconditions: output-only turn_id filter and closed refusal verified")


def check_postconditions() -> None:
    # Path A CLEAR_BUFFER increments turn_id and truncates Phantom Context
    fsm = _speaking_fsm()
    tid = fsm.current_turn_id
    fsm.on_vad_frame(True, 500.0)
    acts = fsm.on_vad_frame(True, 500.0 + BARGE_IN_PATH_A_MS)
    assert any(a.kind == "CLEAR_BUFFER" for a in acts)
    assert fsm.current_turn_id == tid + 1
    ctx = fsm.resolve_phantom_context(tid, chunk_id=1, played_samples=11025, now_ms=1120.0)
    assert ctx == "One two [interrupted by user]", f"got {ctx!r}"

    # Path B backchannel RESUME_AUDIO keeps turn_id unchanged
    fsm2 = _speaking_fsm()
    tid2 = fsm2.current_turn_id
    fsm2.on_vad_frame(True, 500.0)
    fsm2.on_vad_frame(True, 564.0)
    fsm2.on_vad_frame(False, 700.0)
    fsm2.on_vad_frame(False, 764.0)
    res = fsm2.on_path_b_stt_result(tid2, "yeah", "One two three four", 850.0)
    assert len(res) == 1 and res[0].kind == "RESUME_AUDIO"
    assert fsm2.current_turn_id == tid2
    print("PASS postconditions: CLEAR_BUFFER/Phantom Context and RESUME_AUDIO verified")


def check_invariants() -> None:
    # Scoped zombie filter never drops valid turn_id-1 PLAYBACK_STOPPED; Path A never waits for STT
    fsm = _speaking_fsm()
    tid = fsm.current_turn_id
    fsm.on_vad_frame(True, 1000.0)
    # Before 600 ms: no CLEAR_BUFFER
    acts_early = fsm.on_vad_frame(True, 1500.0)
    assert not any(a.kind == "CLEAR_BUFFER" for a in acts_early)
    # At 600 ms: immediate CLEAR_BUFFER without RUN_PATH_B_STT
    acts_600 = fsm.on_vad_frame(True, 1600.0)
    assert any(a.kind == "CLEAR_BUFFER" and a.payload["path"] == "PATH_A" for a in acts_600)
    assert not any(a.kind == "RUN_PATH_B_STT" for a in acts_600)
    assert fsm.should_drop_bot_output(tid) is True
    assert fsm.can_accept_playback_stopped(tid) is True
    print("PASS invariants: Path A skips STT at 600 ms and zombie filter is output-only")


def check_liveness() -> None:
    # From SPEAKING with sustained speech, CLEAR_BUFFER is reached <= 700 ms; without barge-in, IDLE is reached
    fsm = _speaking_fsm()
    fsm.on_vad_frame(True, 1000.0)
    cleared_at = None
    for dt in range(32, 701, 32):
        acts = fsm.on_vad_frame(True, 1000.0 + dt)
        if any(a.kind == "CLEAR_BUFFER" for a in acts):
            cleared_at = dt
            break
    assert cleared_at is not None and cleared_at <= 700, f"cleared_at={cleared_at}"

    fsm2 = _speaking_fsm()
    acts_wd = fsm2.check_speaking_watchdog(350.0 + 1000.0 + 500.0)
    assert any(a.kind == "WATCHDOG_IDLE" for a in acts_wd)
    assert fsm2.state == EngineState.IDLE
    print(f"PASS liveness: CLEAR_BUFFER at {cleared_at} ms <= 700 ms and watchdog reaches IDLE")


CHECKS = {
    "fsm-state": check_state,
    "fsm-transitions": check_transitions,
    "fsm-preconditions": check_preconditions,
    "fsm-postconditions": check_postconditions,
    "fsm-invariants": check_invariants,
    "fsm-liveness": check_liveness,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prop", choices=[*CHECKS.keys(), "all"], default="all")
    args = parser.parse_args()
    if args.prop == "all":
        for fn in CHECKS.values():
            fn()
    else:
        CHECKS[args.prop]()


if __name__ == "__main__":
    main()
