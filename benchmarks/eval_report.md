# Headless Benchmark Report (hybrid-gpu)

- **STT Device:** `cuda` (requested `hybrid-gpu`)
- **Live E2E (50 turns via `http://127.0.0.1:53822`):** M2E p50=663.6 ms / p95=1999.65 ms, STT p50=168.17 ms, LLM TTFT p50=30.81 ms, TTS p50=68.22 ms, Peak VRAM=3460 MiB
- **Piper 5-word TTFA:** 40.08 ms (RTF 0.0254)
- **Orchestration Overhead:** p50=0.0137 ms, p95=0.0223 ms
- **Noise False-Barge-In (100 clips):** 5.00%
- **Smart Turn v3.2 EOT (100 clips):** acc=96.00%, false-interrupt=5.45%, p50=27.72 ms
- **Indian English WER (100 clips):** 17.71%, p50=117.75 ms, p95=177.43 ms
- **FSM Barge-In (100 events):** Duck p95=64.0 ms, Hard-Stop p95=608.0 ms
