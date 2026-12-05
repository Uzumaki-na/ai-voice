# Product Requirements Document (PRD): Local Real-Time Voice AI Engine

**Document Version:** v1.3 (Production-Hardened Spec)

**Target Hardware:** Intel i5-13450HX | 24 GB System RAM | NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)

**Cost Constraint:** ₹0 (100% local execution, zero paid APIs, zero cloud dependencies)

**Architectural Mandate:** Zero high-level voice frameworks (no LiveKit Agents SDK, no Pipecat Pipeline SDK) and **zero PyTorch in the production inference runtime**. All orchestration, state management, and concurrency are built from scratch in pure `asyncio` Python.

---

## 1. Executive Summary & Product Vision

Most student and open-source voice AI projects are thin wrappers around paid APIs or pre-built orchestration SDKs. They suffer from 3–5 second response delays, talk over users during interruptions, corrupt conversation memory when cut off mid-sentence, and crash on consumer laptop GPUs due to bloated PyTorch CUDA contexts.

This project is a **production-grade, full-duplex, local Voice AI orchestration engine** engineered to run within a strict **4.5 GB VRAM ceiling** (on a 6 GB laptop GPU) while targeting sub-second mouth-to-ear latency. Built directly on raw `asyncio`, FastAPI WebSockets, and low-level runtimes (`onnxruntime`, `CTranslate2`, `llama.cpp`), it solves the hardest real-time systems problems in voice AI—overlapped EOT/STT execution, deterministic barge-in with echo/backchannel gating, cooperative cancellation, phantom-context truncation, and audio-native End-of-Turn (EOT) detection—backed by a headless automated benchmark suite.

---

## 2. Goals, Non-Goals & Pass/Fail Success Criteria

### Primary Goals

* **Safe 6 GB VRAM Headroom:** Keep peak GPU memory under **4.5 GB** (leaving ≥ 1.5 GB margin below the 6 GB physical limit for Windows display and CUDA spikes).
* **True Mouth-to-Ear Latency Measurement:** Measure `t_client_audio_played - t_speech_end` using a clock-synced client playback timestamp.
* **Low Orchestration Overhead:** Keep internal engine routing, struct packing, and state transitions **under 5 ms** (p95).
* **Production Failure-Mode Resilience:** Deterministically handle long turns, mid-turn resumptions, acoustic echo, backchannels, zombie frames, and thinking pauses without race conditions.
* **One-Command Local Deployment:** Package the stack via `docker-compose.yml` with `hybrid-gpu` and `cpu` profiles.

### Mandatory Pass/Fail Success Criteria

All metrics are generated headlessly via `benchmarks/run_eval.py` and published in the README:

| Metric | p50 / Rate Target | p95 Target | Min. Sample Size |
| --- | --- | --- | --- |
| **Hybrid GPU Mouth-to-Ear Latency (Normal Turns)** | ≤ 800 ms | ≤ 1,050 ms | `N ≥ 50` turns |
| **CPU-Only Profile Mouth-to-Ear Latency** | ≤ 1,400 ms | ≤ 1,800 ms | `N ≥ 50` turns |
| **Orchestration Overhead** | ≤ 2 ms | < 5 ms | `N ≥ 50` turns |
| **Inter-Chunk Audio Gap (Chunk #1 → #2 Underrun)** | 0 ms | 0 ms (≥ 95% gap-free) | `N ≥ 50` turns |
| **Cancelled STT Worker Drain Delay (`cancel_drain_ms`)** | ≤ 150 ms | ≤ 250 ms | `N ≥ 50` cancels |
| **Barge-In Duck Latency (from speech onset)** | ≤ 80 ms | ≤ 100 ms | `N ≥ 100` events |
| **Barge-In Hard-Stop Latency (from speech onset)** | ≤ 650 ms | ≤ 700 ms | `N ≥ 100` events |
| **EOT False-Interruption Rate (Hesitations / "uhhh")** | ≤ 10% | — | `N ≥ 100` clips |
| **Echo Self-Interruption Rate (Open Speakers)** | ≤ 2% | — | `N ≥ 100` turns |
| **Café Noise False-Barge-In Rate** | ≤ 5% | — | `N ≥ 100` clips |
| **Backchannel False-Cancel Rate ("yeah", "uh-huh")** | ≤ 10% | — | `N ≥ 100` clips |
| **Missed-Interruption Rate (Deliberate Barge-In)** | ≤ 5% | — | `N ≥ 100` clips |
| **Indian English ASR WER (`distil-small.en` / `small.en` int8)** | ≤ 15% | — | `N ≥ 100` clips |

*Note: Fallback EOT turns (where the user stays silent after an `incomplete` prediction) are logged and reported in a separate table row so they do not distort normal-turn p50/p95 metrics.*

### Non-Goals

* **No Telephony/SIP Plumbing:** No Twilio, Telnyx, or IVR integrations.
* **No Multi-Tenant Cloud Scaling:** No Kubernetes load balancing or distributed worker meshes.
* **No Pre-Built Voice Frameworks:** Pipecat and LiveKit source code are studied for architectural reference, but neither SDK may be imported.
* **No PyTorch in Production Runtime:** PyTorch is banned from the serving stack; `transformers` / PyTorch are permitted strictly in an isolated dev/test environment for offline feature-parity tests and optional EOT fine-tuning.

---

## 3. Hardware Constraints, Memory, Storage & Licensing

### 3.1 Hybrid GPU/CPU Allocation (4.5 GB VRAM Ceiling on RTX 4050 6 GB)

To maintain a safe **~1.5 GB margin** below the 6 GB physical limit (accounting for Windows display overhead and CUDA allocator spikes):

| Component | Device | Memory Footprint |
| --- | --- | --- |
| **LLM (`Qwen3-4B-Q4_K_M`, `--ctx-size 2048`, `--cache-type-k q8_0 --cache-type-v q8_0`)** | GPU (RTX 4050) | ~2.7 – 2.8 GB VRAM |
| **STT (`faster-whisper` `distil-small.en` / `small.en`, `int8`)** | GPU (RTX 4050) | ~0.5 – 0.6 GB VRAM |
| **Windows / Display / CUDA Context Overhead** | GPU (RTX 4050) | ~0.8 – 1.0 GB VRAM |
| **Total Peak GPU Memory** | **RTX 4050 (6 GB)** | **~4.0 – 4.4 GB VRAM** (Under 4.5 GB ceiling) |
| **VAD + Smart Turn v3.2 + TTS (Piper / `kokoro-onnx`)** | CPU (i5-13450HX) | ~1.0 – 1.5 GB RAM |
| **FastAPI + OS + Browser + WSL/Docker** | CPU / System | ~6.0 – 8.0 GB RAM |

### 3.2 CPU-Only Fallback Profile (`--profile cpu`)

* **LLM:** `Qwen2.5-1.5B-Instruct-Q4_K_M` (or `Llama-3.2-1B-Instruct-Q4_K_M`) via `llama-server` (CPU).
* **STT:** `faster-whisper` `tiny.en` (`int8` CPU).
* **TTS:** Piper (CPU).

### 3.3 Storage Requirements

* **Lean Native Development Setup (Weeks 1–3):** **~6–8 GB** total free space.
* **Full Dockerized Packaging (Week 4):** Reserve **20–25 GB** of free SSD space for CUDA runtime layers and WSL `.vhdx` build caches.

### 3.4 Licensing Strategy

* Maintained **`OHF-Voice/piper1-gpl`** is **GPL-3.0-or-later**, and **`espeak-ng`** (used by both Piper and `kokoro-onnx`'s default phonemizer path) is **GPL-3.0**.
* Because a subprocess boundary does not automatically settle GPL-3.0 obligations when components are tightly coupled and distributed together, this repository will be licensed **GPL-3.0-or-later** by default (with third-party `MODEL_CARD` notices preserved). If an MIT/Apache-2.0 core is later required, all GPL-3.0 TTS and `espeak-ng` dependencies must be strictly excluded from distribution and replaced with permissive phonemizers.

---

## 4. System Architecture & Latency Budget

### 4.1 Estimated Stage-Target Budget (Hybrid GPU/CPU)

*Note: The total below is an **estimated target range** (sum of stage targets), not a measured p50.*

| Stage | Target (ms) | Execution Strategy |
| --- | --- | --- |
| **VAD Silence Gate** | 200 | Silero VAD (CPU, ONNX); fixed acoustic silence wait |
| **Semantic EOT (`smart-turn-v3.2-cpu.onnx`)** | **0 (overlapped)** | Runs on CPU in parallel with GPU STT |
| **STT (`faster-whisper` `distil-small.en` / `small.en`, `int8`)** | 120 – 180 | GPU (`CTranslate2`) in worker thread |
| **LLM TTFT + First Micro-Clause (3–5 words)** | 160 – 240 | `Qwen3-4B-Q4_K_M` via `llama-server` (`enable_thinking=False`, prefix-cached) |
| **TTS First Micro-Clause (Piper default)** | 60 – 110 | CPU (`0.6–0.8 s` speech). Day-1 benchmark tests `kokoro-onnx` on i5; use Kokoro only if ≤ 150 ms for 5 words |
| **Transport + Client Audio Jitter Buffer** | 50 – 70 | Localhost WebSocket + `AudioWorklet` |
| **Estimated Target Range (Mouth-to-Ear)** | **590 – 800** | Measured via clock-synced `t_client_audio_played - t_speech_end` |

### 4.2 Audio Framing, Dual Buffers & Wire Protocol

* **Client Capture:** Browser `AudioWorklet` captures **16 kHz, 16-bit mono PCM** in **20 ms chunks (320 samples = 640 bytes)**.
* **Server VAD Rebuffering:** Ring-buffer accumulator slices incoming 320-sample chunks into exact **512-sample (32 ms)** frames for Silero VAD.
* **Dual Audio Buffers in `LISTENING`:**
1. **Full-Turn STT Buffer:** Accumulates the entire user utterance (capped at 60 s) so long turns are never truncated.
2. **8-Second EOT Window:** Rolling slice of the trailing 8 seconds (128,000 samples) fed exclusively to `smart-turn-v3.2`.


* **Binary WebSocket Frame Header:** Fixed **12-byte little-endian struct** (`uint8 msg_type`, `uint32 turn_id`, `uint32 chunk_id`, `uint16 sample_rate_hz`, `uint8 flags`) + raw PCM payload.
* **Clock Synchronization:** 3-ping RTT handshake on WebSocket connect to compute `clock_offset_ms`.

### 4.3 Reference Architecture & Reverse-Engineering Map

Inspect open-source internals in `pipecat-ai/pipecat` (BSD-2) and `livekit/agents` (Apache 2.0) before implementing each subsystem—without importing either SDK:

* **Dual-Queue Frame Routing:** Pipecat (`FrameProcessor`, `SystemFrame` vs. `DataFrame`).
* **Audio Windowing & EOT:** Pipecat (`local_smart_turn_v3` analyzer & audio buffer).
* **Barge-In & Phantom Context:** LiveKit Agents (`AgentSession` & playback sync).
* **Clause-Level Chunking:** LiveKit Agents (`tokenize.SentenceTokenizer`).

---

## 5. Finite State Machine (FSM) & Concurrency

### 5.1 Complete 5-State Machine (+ Terminal States)

1. **`IDLE`:** Waiting for user speech.
2. **`LISTENING`:** Appends PCM to the **Full-Turn STT Buffer** and updates the **8-second EOT Window**; runs Silero VAD.
* *When returning from `TRANSCRIBING` on EOT `incomplete`:* Runs the `800 ms`, `1,500 ms`, and `2,000 ms` silence timers here. If no new speech arrives before commit, transitions directly to `THINKING` **reusing the cached STT transcript** (avoiding redundant STT).


3. **`TRANSCRIBING`:** Triggered at `200 ms` VAD silence. Runs `smart-turn-v3.2` (CPU) and `faster-whisper` (GPU) in parallel via `asyncio.gather`.
* *If EOT returns `incomplete`:* Cache the STT result and transition `TRANSCRIBING → LISTENING`.
* *If user resumes speaking:* Gated by **≥ 250 ms sustained VAD speech** (prevents a single cough from cancelling). On sustained speech, set `cancel_event`, discard cached STT, keep appending to the Full-Turn Buffer, and transition `TRANSCRIBING → LISTENING`.


4. **`THINKING`:** EOT confirmed `complete`. Streams tokens from `llama-server` SSE into the clause chunker and dispatches Chunk #1 to TTS.
* *If user resumes speaking:* Gated by **≥ 250 ms sustained VAD speech**. On sustained speech, set `cancel_event`, call `await response.aclose()` on the `httpx` SSE stream, increment `current_turn_id`, and transition `THINKING → LISTENING`.


5. **`SPEAKING`:** Streams synthesized PCM chunks to the client while running VAD on the incoming mic stream.
* *Normal completion (`SPEAKING → IDLE`):* Triggered by client `PLAYBACK_DONE {turn_id}`, backed by a server watchdog timer (`total_sent_audio_ms + 500 ms`).


6. **`ERROR` / `CLOSED`:** Any WebSocket disconnect or unhandled worker exception sets `cancel_event`, closes active HTTP/SSE clients, flushes all queues, and releases session resources.

### 5.2 Cooperative Cancellation & Worker Drain Tracking

* Every turn instantiates a `threading.Event` (`cancel_event`). Worker threads check `cancel_event.is_set()` before and after inference, dropping output if set.
* Because a cancelled `faster-whisper` call still occupies its worker thread until CTranslate2 returns, the engine logs **`cancel_drain_ms`** (time until the worker thread is free for the next turn) and ensures a dedicated 2-worker pool or queue telemetry tracks any queuing delay.

---

## 6. Turn Detection (`smart-turn-v3.2`) & Edge-Case Mitigations

### 6.1 Audio-Native EOT Specification & Feature Parity

* **Pinned Model:** `pipecat-ai/smart-turn-v3` → **`smart-turn-v3.2-cpu.onnx`** (8.68 MB int8 ONNX).
* **Exact Preprocessing Contract:** Features must match `WhisperFeatureExtractor(chunk_length=8)` with **`do_normalize=True`** (zero-mean, unit-variance normalization—*not* the Whisper default) and **left-padding** (inserting zeros at the beginning of audio shorter than 8 seconds).
* **Mandatory Offline Parity Test:** `tests/test_eot_features.py` (run in an isolated dev venv with `transformers` installed) verifies `np.allclose(atol=1e-4)` between our zero-PyTorch NumPy/SciPy feature extractor and `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)` across short, exact, and > 8 s clips.

### 6.2 Production Edge-Case Matrix

| Edge Case | Required Mitigation |
| --- | --- |
| **1. Zombie Frames (Scoped to Bot Output Only)** | Apply the `frame.turn_id != current_turn_id: drop()` filter **strictly to bot output frames** (LLM tokens, TTS chunks, server→client audio). Client→server mic audio and `PLAYBACK_STOPPED` messages referencing `current_turn_id - 1` are explicitly exempted so valid telemetry and new speech are never dropped. |
| **2. Barge-In, Echo & Backchannels (Unified Timeline)** | Measured **from user speech onset**: (1) At **≤ 100 ms** of tentative VAD speech during `SPEAKING`, emit `DUCK_AUDIO` (drop volume to 15%). (2) Run a fast confirmation window up to **600 ms**: if speech stops `< 600 ms` and fast STT matches the last 2 s of TTS (echo) OR a backchannel allowlist (`"yeah"`, `"uh-huh"`, `"mm-hmm"`, `"okay"`), emit `RESUME_AUDIO`. (3) Otherwise (sustained speech ≥ 600 ms or non-backchannel content), emit `CLEAR_BUFFER` for a hard stop within **≤ 700 ms** of speech onset. |
| **3. Phantom Context** | Map every `chunk_id` to `(text_clause, num_samples, sample_rate)`. On `CLEAR_BUFFER`, client replies with `PLAYBACK_STOPPED {turn_id, chunk_id, played_samples}`. Server commits all completed chunks plus the proportional word prefix of `chunk_id` and appends `[interrupted by user]`. If `PLAYBACK_STOPPED` times out (100 ms), fall back to `min(wall_time_since_chunk_sent, chunk_duration)`. |
| **4. Micro-Chunk Underruns** | Chunk #1 flushes at 3–5 words (~0.6–0.8 s audio) for fast TTFA; Chunk #2+ uses a rule-aware sentence boundary detector (protecting `Dr.`, `Mr.`, decimals, URLs). Instrument `chunk_gap_ms` on the client `AudioWorklet` to verify Chunk #2 arrives before Chunk #1 finishes. |
| **5. Qwen3 Thinking-Token Latency** | Explicitly set `enable_thinking=False` in `llama-server` chat template and sampling params (`Temperature=0.7`, `TopP=0.8`, `TopK=20`, `PresencePenalty=1.5`). |
| **6. Queue Backpressure** | Bounded `asyncio.Queue(maxsize=N)` between stages to prevent unbounded memory growth on slower CPU profiles. |

---

## 7. Observability, Benchmarking & README Positioning

### 7.1 Headless Benchmark Suite (`benchmarks/run_eval.py`)

1. **Context Table: Local 6 GB Laptop vs. Published Cloud Figures *(Not Like-for-Like)*:**
Explicitly label the README table **"Not Like-for-Like (Localhost WebSocket vs. Cloud PSTN/WebRTC)"** and make no "parity" claims until measured. Cite each external figure with its exact source and methodology:
* **OpenBenchmarks (2026, caller-side real PSTN phone calls, dual-channel audio VAD):** Vapi **1,558 ms p50 / 2,008 ms p95** ($0.0836/min); Retell AI **1,740 ms p50 / 2,259 ms p95** ($0.1341/min); Telnyx **1,296 ms p50**.
* **Tested Media (2026, optimized vendor-selected stacks):** Vapi **720 ms p50 / 1,050 ms p95**; Retell AI **680 ms p50 / 920 ms p95**.
* **Our Engine (Localhost WebSocket, RTX 4050 6 GB + i5-13450HX, ₹0/min):** Measured p50 / p95 mouth-to-ear latency, tail ratio (`p95 / p50`), and fallback-turn latency reported separately.


2. **Architecture Gain:** Sequential pipeline (full LLM → full TTS, sequential EOT → STT) vs. Parallel EOT/STT + Micro-chunked streaming pipeline.
3. **Day-1 CPU TTS Benchmark:** Piper vs. `kokoro-onnx` on i5-13450HX (5-word micro-clause TTFA, RTF, RAM, `chunk_gap_ms`).
4. **EOT Evaluation & Optional Fine-Tuning:** Silero VAD only vs. Silero + Stock `smart-turn-v3.2` vs. Silero + Custom fine-tuned checkpoint (`smart-turn-data-v3.2`) on `N ≥ 100` Indian English hesitation clips.

---

## 8. 6-Week Execution Roadmap

| Timeline | Milestone | Key Deliverable |
| --- | --- | --- |
| **Week 1** | Day-1 TTS Benchmark, Wire Protocol & VAD | Benchmark Piper vs. `kokoro-onnx` on i5; build FastAPI WebSocket + 12-byte binary header + `AudioWorklet` (320→512 ring buffer, dual STT/EOT buffers) + `onnxruntime` Silero VAD + 3-ping clock sync. |
| **Week 2** | Parallel EOT/STT & Hybrid Pipeline | Implement NumPy/SciPy `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)` with offline parity test + `smart-turn-v3.2-cpu.onnx` in parallel with GPU `faster-whisper`, `llama-server` (`Qwen3-4B`, `ctx=2048`, `q8_0` KV cache, `enable_thinking=False`), micro-chunker, and Piper TTS. Verify peak VRAM ≤ 4.5 GB. |
| **Week 3** | 5-State FSM, Barge-In & Edge Cases | Implement cooperative `cancel_event` + `cancel_drain_ms`, `DUCK_AUDIO` (≤ 100 ms) / hard-stop (≤ 700 ms) echo & backchannel gate, output-only `turn_id` zombie filter, `PLAYBACK_STOPPED` Phantom Context truncation, and `PLAYBACK_DONE` watchdog. |
| **Week 4** | Latency UI, Headless Evals & Docker | Build split-screen Latency Waterfall UI (including `chunk_gap_ms`), run `benchmarks/run_eval.py` across `N ≥ 100` robustness/WER clips, and package `hybrid-gpu` + `cpu` `docker-compose.yml` under GPL-3.0-or-later. |
| **Week 5** | Open-Source Contributions | Submit and merge 2–3 targeted PRs to `pipecat-ai/pipecat`, `livekit/agents`, or `SYSTRAN/faster-whisper`. |
| **Week 6** | Proof-First Distribution | Record a 60–90 s unedited demo video showing noisy barge-in, hesitation handling, Phantom Context truncation, and the live latency waterfall on a 6 GB laptop; publish README benchmark table and email 20 remote-friendly Voice AI CTOs. |