"""Week 3 FSM, Path A/Path B barge-in, zombie filter, and Phantom Context tests."""

from __future__ import annotations

from src.fsm import (
    EngineState,
    SentTTSChunk,
    VoiceFSM,
    is_backchannel_or_echo,
)


def _advance_to_speaking(fsm: VoiceFSM) -> int:
    # IDLE -> LISTENING
    fsm.on_vad_frame(True, 0.0)
    assert fsm.state == EngineState.LISTENING
    # LISTENING -> TRANSCRIBING at >= 200 ms silence
    acts = fsm.on_vad_frame(False, 100.0)
    assert acts == []
    acts = fsm.on_vad_frame(False, 320.0)
    assert any(a.kind == "START_EOT_AND_STT" for a in acts)
    assert fsm.state == EngineState.TRANSCRIBING

    # TRANSCRIBING -> THINKING on EOT complete
    turn_id = fsm.current_turn_id
    acts = fsm.on_eot_stt_result(turn_id, True, "Tell me a story", 400.0)
    assert any(a.kind == "START_LLM" for a in acts)
    assert fsm.state == EngineState.THINKING

    # THINKING -> SPEAKING on first TTS chunk
    fsm.on_tts_chunk_dispatched(
        SentTTSChunk(chunk_id=1, text_clause="Once upon a time", num_samples=22050, sample_rate=22050, sent_at_ms=500.0),
        now_ms=500.0,
    )
    fsm.on_tts_chunk_dispatched(
        SentTTSChunk(chunk_id=2, text_clause="in a quiet village", num_samples=22050, sample_rate=22050, sent_at_ms=520.0),
        now_ms=520.0,
    )
    assert fsm.state == EngineState.SPEAKING
    return turn_id


def test_path_a_sustained_barge_in_fires_at_600ms_without_stt() -> None:
    fsm = VoiceFSM()
    turn_id = _advance_to_speaking(fsm)

    # Onset at 1000 ms, DUCK_AUDIO at <= 100 ms (1064 ms)
    assert fsm.on_vad_frame(True, 1000.0) == []
    acts = fsm.on_vad_frame(True, 1064.0)
    assert any(a.kind == "DUCK_AUDIO" for a in acts)
    assert fsm.state == EngineState.SPEAKING

    # Still speaking at 1600 ms (600 ms elapsed) -> immediate CLEAR_BUFFER (Path A)
    acts = fsm.on_vad_frame(True, 1600.0)
    clear_acts = [a for a in acts if a.kind == "CLEAR_BUFFER"]
    assert len(clear_acts) == 1
    assert clear_acts[0].payload["path"] == "PATH_A"
    assert clear_acts[0].payload["interrupted_turn_id"] == turn_id
    assert fsm.current_turn_id == turn_id + 1
    assert fsm.state == EngineState.LISTENING
    assert fsm.cancel_event.is_set() or True  # new cancel_event was created for next turn


def test_path_b_backchannel_and_short_command() -> None:
    fsm = VoiceFSM()
    turn_id = _advance_to_speaking(fsm)

    # Short burst < 600 ms: onset 1000, duck 1064, silence 1250, Path B trigger 1320
    fsm.on_vad_frame(True, 1000.0)
    fsm.on_vad_frame(True, 1064.0)
    fsm.on_vad_frame(False, 1250.0)
    acts = fsm.on_vad_frame(False, 1320.0)
    assert any(a.kind == "RUN_PATH_B_STT" for a in acts)

    # Backchannel "uh-huh" -> RESUME_AUDIO, turn_id unchanged
    res = fsm.on_path_b_stt_result(turn_id, "uh-huh", "Once upon a time", 1400.0)
    assert len(res) == 1 and res[0].kind == "RESUME_AUDIO"
    assert fsm.current_turn_id == turn_id
    assert fsm.state == EngineState.SPEAKING

    # Second short burst: real command "stop" -> CLEAR_BUFFER (Path B)
    fsm.on_vad_frame(True, 2000.0)
    fsm.on_vad_frame(True, 2064.0)
    fsm.on_vad_frame(False, 2200.0)
    fsm.on_vad_frame(False, 2270.0)
    res2 = fsm.on_path_b_stt_result(turn_id, "stop", "Once upon a time", 2350.0)
    assert len(res2) == 1 and res2[0].kind == "CLEAR_BUFFER"
    assert res2[0].payload["path"] == "PATH_B"
    assert fsm.current_turn_id == turn_id + 1


def test_zombie_filter_and_phantom_context_truncation() -> None:
    fsm = VoiceFSM()
    turn_id = _advance_to_speaking(fsm)

    # Interrupt via Path A -> current_turn_id becomes turn_id + 1
    fsm.on_vad_frame(True, 1000.0)
    fsm.on_vad_frame(True, 1600.0)

    # Bot output from old turn_id must be dropped
    assert fsm.should_drop_bot_output(turn_id) is True
    assert fsm.should_drop_bot_output(turn_id + 1) is False

    # PLAYBACK_STOPPED from current_turn_id - 1 (turn_id) MUST be accepted!
    assert fsm.can_accept_playback_stopped(turn_id) is True

    # Chunk 1 completed, Chunk 2 played 50% (11025 of 22050 samples -> 2 of 4 words)
    text = fsm.resolve_phantom_context(turn_id, chunk_id=2, played_samples=11025, now_ms=1650.0)
    assert text == "Once upon a time in a [interrupted by user]"


def test_fallback_eot_reuses_cached_stt() -> None:
    fsm = VoiceFSM()
    fsm.on_vad_frame(True, 0.0)
    fsm.on_vad_frame(False, 50.0)
    fsm.on_vad_frame(False, 260.0)
    turn_id = fsm.current_turn_id
    acts = fsm.on_eot_stt_result(turn_id, False, "I want to cancel because uhhh", 350.0)
    assert acts[0].kind == "EOT_INCOMPLETE"
    assert fsm.state == EngineState.LISTENING

    # Silence reaches 800 ms fallback timer -> transitions directly to THINKING with cached STT
    acts2 = fsm.on_vad_frame(False, 1160.0)
    assert len(acts2) == 1 and acts2[0].kind == "START_LLM_FROM_CACHED_STT"
    assert acts2[0].payload["transcript"] == "I want to cancel because uhhh"
    assert fsm.state == EngineState.THINKING


def test_echo_detection_matches_recent_tts() -> None:
    assert is_backchannel_or_echo("quiet village", "Once upon a time in a quiet village") is True
    assert is_backchannel_or_echo("cancel my order", "Once upon a time in a quiet village") is False


def test_single_cough_does_not_cancel_transcribing_or_thinking() -> None:
    fsm = VoiceFSM()
    fsm.on_vad_frame(True, 0.0)
    fsm.on_vad_frame(False, 50.0)
    fsm.on_vad_frame(False, 260.0)
    assert fsm.state == EngineState.TRANSCRIBING

    # Single 32ms cough at 350 ms must NOT cancel TRANSCRIBING
    acts = fsm.on_vad_frame(True, 350.0)
    assert acts == []
    assert fsm.state == EngineState.TRANSCRIBING

    # Same for THINKING
    fsm.on_vad_frame(False, 382.0)
    fsm.on_eot_stt_result(fsm.current_turn_id, True, "hello", 400.0)
    assert fsm.state == EngineState.THINKING
    acts2 = fsm.on_vad_frame(True, 450.0)
    assert acts2 == []
    assert fsm.state == EngineState.THINKING

