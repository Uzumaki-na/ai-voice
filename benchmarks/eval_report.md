# Headless Benchmark Report (hybrid-gpu)

- **STT Device:** `cuda` (requested `hybrid-gpu`)
- **Live E2E (50 turns via `http://127.0.0.1:62615`):** M2E p50=673.93 ms / p95=1341.26 ms, STT p50=187.82 ms, LLM TTFT p50=38.94 ms, TTS p50=60.1 ms, Peak VRAM=3437 MiB
- **Piper 5-word TTFA:** 41.35 ms (RTF 0.027)
- **Orchestration Overhead:** p50=0.0136 ms, p95=0.0225 ms
- **Noise False-Barge-In (100 clips):** 5.00%
- **Smart Turn v3.2 EOT (100 clips):** acc=96.00%, false-interrupt=5.45%, p50=28.5 ms
- **Indian English WER (100 clips):** 19.38%, p50=127.37 ms, p95=180.6 ms
- **FSM Barge-In (100 events):** Duck p95=64.0 ms, Hard-Stop p95=608.0 ms
