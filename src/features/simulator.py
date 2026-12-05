"""Deterministic FSM scenario simulator for UI demo & regression checks.

Cut hint: delete src/features/simulator.py and its 2-line hook in src/server.py.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.fsm import EngineState, SentTTSChunk, VoiceFSM

router = APIRouter(prefix="/api/sim", tags=["simulator"])


@router.post("/scenario/{kind}")
async def run_scenario(kind: str) -> dict[str, object]:
    fsm = VoiceFSM()
    events: list[dict[str, object]] = []

    if kind == "path_a":
        fsm.state = EngineState.SPEAKING
        fsm.current_turn_id = 1
        fsm.on_tts_chunk_dispatched(
            SentTTSChunk(1, "Let me check that order for you right now.", 44100, 22050, 0.0),
            0.0,
        )
        for t in (100.0, 164.0, 400.0, 700.0):
            for act in fsm.on_vad_frame(True, t):
                events.append({"t_ms": t, "action": act.kind, **act.payload})
        phantom = fsm.resolve_phantom_context(1, chunk_id=1, played_samples=16000, now_ms=720.0)
        events.append({"t_ms": 720.0, "action": "PHANTOM_CONTEXT", "text": phantom})

    elif kind == "path_b_backchannel":
        fsm.state = EngineState.SPEAKING
        fsm.current_turn_id = 1
        fsm.on_tts_chunk_dispatched(
            SentTTSChunk(1, "Your package arrives tomorrow morning.", 44100, 22050, 0.0),
            0.0,
        )
        for t in (100.0, 164.0):
            for act in fsm.on_vad_frame(True, t):
                events.append({"t_ms": t, "action": act.kind, **act.payload})
        for t in (300.0, 364.0):
            for act in fsm.on_vad_frame(False, t):
                events.append({"t_ms": t, "action": act.kind, **act.payload})
        for act in fsm.on_path_b_stt_result(1, "uh-huh", "Your package arrives tomorrow morning.", 450.0):
            events.append({"t_ms": 450.0, "action": act.kind, **act.payload})

    elif kind == "hesitation_eot":
        fsm.on_vad_frame(True, 0.0)
        fsm.on_vad_frame(False, 50.0)
        for act in fsm.on_vad_frame(False, 260.0):
            events.append({"t_ms": 260.0, "action": act.kind, **act.payload})
        for act in fsm.on_eot_stt_result(1, False, "I want to cancel because uhhh", 350.0):
            events.append({"t_ms": 350.0, "action": act.kind, **act.payload})
        for act in fsm.on_vad_frame(False, 1160.0):
            events.append({"t_ms": 1160.0, "action": act.kind, **act.payload})
    else:
        raise HTTPException(status_code=404, detail=f"Unknown scenario: {kind}")

    return {"scenario": kind, "final_state": fsm.state.value, "turn_id": fsm.current_turn_id, "events": events}
