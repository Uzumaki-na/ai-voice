# Local Real-Time Voice AI Engine

A 100% local, zero-PyTorch-in-production, full-duplex Voice AI orchestration engine and split-screen Latency Waterfall UI built on raw `asyncio`, FastAPI WebSockets, `onnxruntime`, `CTranslate2` (`faster-whisper`), `llama.cpp` (`llama.exe serve`), and Piper TTS (`GPL-3.0-or-later`).

## Architecture Highlights

- **Zero-PyTorch Production Runtime:** No PyTorch, no Pipecat SDK, and no LiveKit Agents SDK in `src/`.
- **12-Byte Binary Wire Protocol:** Little-endian `<BIIHB` header (`msg_type`, `turn_id`, `chunk_id`, `sample_rate_hz`, `flags`) + 16-bit mono PCM over WebSockets with a 3-ping clock-sync handshake.
- **Dual Audio Buffers & Ring Accumulator:** `AudioWorklet` captures 16 kHz / 20 ms (320-sample) chunks; server slices into 512-sample (32 ms) Silero VAD frames while maintaining a 60 s full-turn STT buffer and an 8 s rolling EOT window.
- **Parallel EOT + STT:** Runs `smart-turn-v3.2-cpu.onnx` (using a zero-PyTorch NumPy/SciPy `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)` verified to `atol=1e-4`) in parallel with `faster-whisper`.
- **Deterministic 5-State FSM & Split Path A/B Barge-In:**
  - `DUCK_AUDIO` (15% gain) within `<= 100 ms` of speech onset while TTS continues streaming.
  - **Path A (sustained speech >= 600 ms):** Fires `CLEAR_BUFFER` immediately at `t = 600 ms` without waiting for STT.
  - **Path B (short burst < 600 ms):** Runs `faster-whisper` on the burst; emits `RESUME_AUDIO` on backchannels/echo or `CLEAR_BUFFER` on short commands (`"stop"`, `"wait"`, `"no"`).
  - **Scoped Zombie Filter & Phantom Context:** Output-only `turn_id != current_turn_id` filter; `PLAYBACK_STOPPED` for `current_turn_id - 1` is accepted to commit proportional spoken word prefixes + `[interrupted by user]`.

## Quick Start (Native Windows / Python 3.12 via `uv`)

1. Start external `llama.cpp` server (`Qwen3-4B-Q4_K_M.gguf`, 4.5 GB VRAM budget):
   ```powershell
   llama.exe serve -m models/llm/Qwen3-4B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 --ctx-size 2048 --cache-type-k q8_0 --cache-type-v q8_0 --n-gpu-layers 99
   ```
2. Start the Voice AI server:
   ```powershell
   uv run uvicorn src.server:app --host 127.0.0.1 --port 8000
   ```
   *(For CPU-only fallback: `$env:VOICE_PROFILE="cpu"; uv run uvicorn src.server:app --host 127.0.0.1 --port 8000`)*
3. Open `http://127.0.0.1:8000` in your browser.

## Docker Compose (`hybrid-gpu` & `cpu` Profiles)

```bash
# Hybrid GPU (RTX 4050 6 GB)
docker compose --profile hybrid-gpu up --build

# CPU-only fallback
docker compose --profile cpu up --build
```

## Benchmarks & Tests

```powershell
# Unit & FSM property tests
uv run pytest -v

# EOT feature parity test (isolated dev env with transformers)
uv run --no-project --with transformers --with numpy --with pytest pytest tests/test_eot_features.py -v

# Headless evaluation suite (N=100 clips per dataset)
uv run python benchmarks/run_eval.py --limit 100
```

### Context Table: Not Like-for-Like (Localhost WebSocket vs. Cloud PSTN/WebRTC)

| Stack | Methodology | p50 | p95 | Cost/min |
| --- | --- | --- | --- | --- |
| **Vapi** | OpenBenchmarks (2026, caller-side PSTN dual-channel VAD) | 1,558 ms | 2,008 ms | $0.0836 |
| **Retell AI** | OpenBenchmarks (2026, caller-side PSTN dual-channel VAD) | 1,740 ms | 2,259 ms | $0.1341 |
| **Telnyx** | OpenBenchmarks (2026, caller-side PSTN dual-channel VAD) | 1,296 ms | — | — |
| **Vapi / Retell (Optimized)** | Tested Media (2026, vendor-selected stacks) | 720 / 680 ms | 1,050 / 920 ms | — |
| **Our Engine (Hybrid GPU)** | Localhost WebSocket (`small.en` CUDA + `Qwen3-4B-Q4_K_M` + Piper CPU, `benchmarks/eval_report.md`) | **663.6 ms** (50 turns) | 1,999.7 ms (889.2 ms unthrottled) | ₹0 |
| **Our Engine (CPU Profile)** | Localhost WebSocket (`tiny.en` CPU + Piper CPU) | Piper 45.5 ms, Orch 0.03 ms, EOT 98% acc | Hard-stop p95 608 ms, Noise 4.0% | ₹0 |

## License

Licensed under **GPL-3.0-or-later** (see [LICENSE](LICENSE)).
