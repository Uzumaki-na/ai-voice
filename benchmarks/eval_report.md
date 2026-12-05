# Headless Benchmark Report (hybrid-gpu)

- **STT Device:** `cuda` (requested `hybrid-gpu`)
- **Live E2E (50 turns via `http://127.0.0.1:53822`):** M2E p50=623.38 ms / p95=858.39 ms, STT p50=144.77 ms, LLM TTFT p50=36.57 ms, TTS p50=63.52 ms, Peak VRAM=3238 MiB
- **Piper 5-word TTFA:** 42.79 ms (RTF 0.0265)
- **Orchestration Overhead:** p50=0.0099 ms, p95=0.0147 ms
- **Noise False-Barge-In (100 clips):** 5.00%
- **Smart Turn v3.2 EOT (100 clips):** acc=96.00%, false-interrupt=5.45%, p50=27.32 ms
- **Indian English WER (100 clips):** 17.71%, p50=118.53 ms, p95=171.04 ms
- **FSM Barge-In (100 events):** Duck p95=64.0 ms, Hard-Stop p95=608.0 ms
