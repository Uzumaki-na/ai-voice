# Headless Benchmark Report (hybrid-gpu)

- **STT Device:** `cuda` (requested `hybrid-gpu`)
- **Live E2E (50 turns via `http://127.0.0.1:53822`):** M2E p50=729.62 ms / p95=2306.95 ms, STT p50=139.28 ms, LLM TTFT p50=44.53 ms, TTS p50=82.57 ms, Peak VRAM=3647 MiB
- **Piper 5-word TTFA:** 42.9 ms (RTF 0.0283)
- **Orchestration Overhead:** p50=0.0274 ms, p95=0.0362 ms
- **Noise False-Barge-In (100 clips):** 5.00%
- **Smart Turn v3.2 EOT (100 clips):** acc=96.00%, false-interrupt=5.45%, p50=87.13 ms
- **Indian English WER (100 clips):** 21.46%, p50=92.55 ms, p95=109.65 ms
- **FSM Barge-In (100 events):** Duck p95=64.0 ms, Hard-Stop p95=608.0 ms
