"""Headless benchmark and evaluation suite for the local Voice AI Engine."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import psutil
import soundfile as sf

from src.audio_buffers import VAD_FRAME_SAMPLES
from src.eot import SmartTurnEOT
from src.fsm import EngineState, SentTTSChunk, VoiceFSM
from src.stt import DEFAULT_STT_MODEL_CPU, DEFAULT_STT_MODEL_GPU, WhisperSTT
from src.tts import PiperTTS
from src.vad import SileroVAD

AUDIO_ROOT = Path("benchmarks/audio")


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _read_wav_f32(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


_CONTRACTIONS = {
    "ain't": "is not", "aren't": "are not", "can't": "cannot", "couldn't": "could not",
    "didn't": "did not", "doesn't": "does not", "don't": "do not", "hadn't": "had not",
    "hasn't": "has not", "haven't": "have not", "he'd": "he would", "he'll": "he will",
    "he's": "he is", "i'd": "i would", "i'll": "i will", "i'm": "i am", "i've": "i have",
    "isn't": "is not", "it's": "it is", "let's": "let us", "mightn't": "might not",
    "mustn't": "must not", "shan't": "shall not", "she'd": "she would", "she'll": "she will",
    "she's": "she is", "shouldn't": "should not", "that's": "that is", "there's": "there is",
    "they'd": "they would", "they'll": "they will", "they're": "they are", "they've": "they have",
    "we'd": "we would", "we're": "we are", "we've": "we have", "weren't": "were not",
    "what's": "what is", "where's": "where is", "who's": "who is", "won't": "will not",
    "wouldn't": "would not", "you'd": "you would", "you'll": "you will", "you're": "you are",
    "you've": "you have",
}

_NUM_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
    "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
    "11": "eleven", "12": "twelve", "13": "thirteen", "14": "fourteen", "15": "fifteen",
    "16": "sixteen", "17": "seventeen", "18": "eighteen", "19": "nineteen",
    "20": "twenty", "30": "thirty", "40": "forty", "50": "fifty",
    "60": "sixty", "70": "seventy", "80": "eighty", "90": "ninety",
}


def _num_to_words(tok: str) -> str:
    if tok in _NUM_WORDS:
        return _NUM_WORDS[tok]
    if tok.isdigit():
        n = int(tok)
        if 20 < n < 100:
            tens, ones = divmod(n, 10)
            return f"{_NUM_WORDS[str(tens * 10)]} {_NUM_WORDS[str(ones)]}"
    return tok


def english_text_normalize(text: str) -> list[str]:
    """Whisper-style EnglishTextNormalizer: lowercase, contractions, hyphens, numbers, punctuation."""
    s = text.lower()
    s = re.sub(r"[’`]", "'", s)
    for k, v in _CONTRACTIONS.items():
        s = re.sub(rf"\b{re.escape(k)}\b", v, s)
    s = re.sub(r"\b(\w+)'s\b", r"\1 s", s)
    s = s.replace("-", " ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    words = []
    for w in s.split():
        if w in ("uh", "um", "hmm", "mm", "er", "ah"):
            continue
        words.extend(_num_to_words(w).split())
    return words


def _word_error_rate(ref: str, hyp: str) -> tuple[int, int]:
    r_words = english_text_normalize(ref)
    h_words = english_text_normalize(hyp)
    n, m = len(r_words), len(h_words)
    if n == 0:
        return (0, 0)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if r_words[i - 1] == h_words[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m], n


def eval_tts(tts: PiperTTS) -> dict[str, object]:
    prompts = [
        "I can help with that.",
        "Sure, let us check now.",
        "Hold on one second please.",
        "Got it, moving forward now.",
        "Here is the quick answer.",
    ]
    tts.synthesize("Warmup.")
    synth_ms = []
    rtfs = []
    for p in prompts:
        res = tts.synthesize(p)
        synth_ms.append(res.synth_ms)
        rtfs.append(res.synth_ms / max(1.0, res.duration_ms))
    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    return {
        "mean_5word_ttfa_ms": round(float(np.mean(synth_ms)), 2),
        "p95_5word_ttfa_ms": round(float(np.percentile(synth_ms, 95)), 2),
        "mean_rtf": round(float(np.mean(rtfs)), 4),
        "rss_mb": round(rss_mb, 1),
    }


def eval_noise_false_barge_in(vad: SileroVAD, limit: int | None = None) -> dict[str, object]:
    meta_path = AUDIO_ROOT / "background_noise" / "metadata.jsonl"
    rows = _load_jsonl(meta_path, limit=limit)
    false_barge_ins = 0
    for row in rows:
        wav = _read_wav_f32(AUDIO_ROOT / "background_noise" / row["file"])
        vad.reset()
        fsm = VoiceFSM()
        fsm.state = EngineState.SPEAKING
        fsm.current_turn_id = 1
        triggered = False
        for i in range(0, len(wav) - VAD_FRAME_SAMPLES + 1, VAD_FRAME_SAMPLES):
            _, prob = vad.is_speech(wav[i : i + VAD_FRAME_SAMPLES])
            is_sp = prob >= 0.65
            now_ms = (i / 16000.0) * 1000.0
            for act in fsm.on_vad_frame(is_sp, now_ms):
                if act.kind == "CLEAR_BUFFER":
                    triggered = True
                    break
            if triggered:
                break
        if triggered:
            false_barge_ins += 1
    total = len(rows)
    return {
        "clips": total,
        "false_barge_ins": false_barge_ins,
        "false_barge_in_rate": round(false_barge_ins / max(1, total), 4),
    }


def eval_eot(eot: SmartTurnEOT, limit: int | None = None) -> dict[str, object]:
    meta_path = AUDIO_ROOT / "eot_test" / "metadata.jsonl"
    rows = _load_jsonl(meta_path, limit=limit)
    correct = 0
    false_interrupts = 0
    incomplete_total = 0
    latencies = []
    for row in rows:
        wav = _read_wav_f32(AUDIO_ROOT / "eot_test" / row["file"])
        res = eot.predict(wav)
        latencies.append(res.infer_ms)
        expected = bool(row["endpoint_bool"])
        if res.is_complete == expected:
            correct += 1
        if not expected:
            incomplete_total += 1
            if res.is_complete:
                false_interrupts += 1
    total = len(rows)
    return {
        "clips": total,
        "accuracy": round(correct / max(1, total), 4),
        "incomplete_clips": incomplete_total,
        "false_interruption_rate": round(false_interrupts / max(1, incomplete_total), 4),
        "p50_infer_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
        "p95_infer_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
    }


def eval_indian_english_wer(stt: WhisperSTT, limit: int | None = None) -> dict[str, object]:
    meta_path = AUDIO_ROOT / "indian_english_wer" / "metadata.jsonl"
    rows = _load_jsonl(meta_path, limit=limit)
    total_edits = 0
    total_words = 0
    latencies = []
    for row in rows:
        wav = _read_wav_f32(AUDIO_ROOT / "indian_english_wer" / row["file"])
        res = stt.transcribe_sync(wav)
        latencies.append(res.infer_ms)
        edits, words = _word_error_rate(row["text"], res.text)
        total_edits += edits
        total_words += words
    return {
        "clips": len(rows),
        "wer": round(total_edits / max(1, total_words), 4),
        "p50_stt_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
        "p95_stt_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
    }


def eval_fsm_barge_in_synthetic() -> dict[str, object]:
    duck_latencies = []
    hard_stop_latencies = []
    for _ in range(100):
        fsm = VoiceFSM()
        fsm.state = EngineState.SPEAKING
        fsm.current_turn_id = 1
        fsm.on_tts_chunk_dispatched(SentTTSChunk(1, "Hello world", 22050, 22050, 0.0), 0.0)
        t = 100.0
        while t <= 800.0:
            acts = fsm.on_vad_frame(True, t)
            for a in acts:
                if a.kind == "DUCK_AUDIO":
                    duck_latencies.append(t - 100.0)
                elif a.kind == "CLEAR_BUFFER":
                    hard_stop_latencies.append(t - 100.0)
            t += 32.0
    return {
        "events": 100,
        "duck_p95_ms": round(float(np.percentile(duck_latencies, 95)), 2),
        "hard_stop_p95_ms": round(float(np.percentile(hard_stop_latencies, 95)), 2),
    }


def eval_orchestration_overhead() -> dict[str, object]:
    from src.audio_buffers import DualAudioBuffers, VadRingAccumulator
    from src.protocol import BinaryAudioFrame, BinaryMsgType

    ring = VadRingAccumulator()
    bufs = DualAudioBuffers()
    fsm = VoiceFSM()
    pcm = np.zeros(320, dtype="<i2").tobytes()
    times_ms = []
    for seq in range(1, 101):
        t0 = time.perf_counter()
        raw = BinaryAudioFrame(BinaryMsgType.MIC_AUDIO, 1, seq, 16000, 0, pcm).pack()
        frame = BinaryAudioFrame.unpack(raw)
        for vf in ring.push_int16(frame.pcm_bytes):
            bufs.append(vf)
            fsm.on_vad_frame(False, seq * 20.0)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "frames": 100,
        "p50_ms": round(float(np.percentile(times_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
    }


def eval_live_e2e_turns(
    eot: SmartTurnEOT,
    stt: WhisperSTT,
    tts: PiperTTS,
    llama_url: str,
    limit: int = 50,
) -> dict[str, object]:
    """Run real clean_latency audio clips end-to-end through EOT+STT -> live llama-server -> Chunker -> Piper."""
    import asyncio
    import subprocess
    from src.chunker import ClauseChunker
    from src.llm import LlamaServerClient

    meta_path = AUDIO_ROOT / "clean_latency" / "metadata.jsonl"
    rows = _load_jsonl(meta_path, limit=limit)

    async def _run_all() -> tuple[list[float], list[float], list[float], list[float], int, list[dict]]:
        llm = LlamaServerClient(llama_url)
        m2e_list: list[float] = []
        stt_list: list[float] = []
        ttft_list: list[float] = []
        tts_list: list[float] = []
        turn_logs: list[dict] = []
        peak_vram = 0

        # Warmup STT + LLM + TTS
        stt.transcribe_sync(np.zeros(16000, dtype=np.float32))
        async for _ in llm.stream_chat([{"role": "user", "content": "Say ok."}]):
            pass

        for idx, row in enumerate(rows):
            wav = _read_wav_f32(AUDIO_ROOT / "clean_latency" / row["file"])
            t_parallel0 = time.perf_counter()
            eot_task = asyncio.to_thread(eot.predict, wav)
            stt_task = stt.transcribe(wav)
            eot_res, stt_res = await asyncio.gather(eot_task, stt_task)
            parallel_ms = (time.perf_counter() - t_parallel0) * 1000.0
            stt_list.append(stt_res.infer_ms)

            prompt = stt_res.text.strip() or row["text"]
            chunker = ClauseChunker(first_chunk_words=3)
            t_llm0 = time.perf_counter()
            first_clause = ""
            ttft_ms = 0.0
            async for tok in llm.stream_chat(
                [
                    {"role": "system", "content": "Reply in one short spoken sentence."},
                    {"role": "user", "content": prompt},
                ]
            ):
                if tok.is_first and tok.ttft_ms is not None:
                    ttft_ms = tok.ttft_ms
                clauses = chunker.push(tok.token)
                if clauses:
                    first_clause = clauses[0]
                    break
            if not first_clause:
                flushed = chunker.flush()
                first_clause = flushed[0] if flushed else "Okay."
            llm_first_clause_ms = (time.perf_counter() - t_llm0) * 1000.0
            ttft_list.append(ttft_ms)

            tts_res = await asyncio.to_thread(tts.synthesize, first_clause)
            tts_list.append(tts_res.synth_ms)

            # 200 ms VAD silence gate + parallel EOT/STT + LLM first clause + TTS first clause + ~15 ms transport
            est_m2e = 200.0 + parallel_ms + llm_first_clause_ms + tts_res.synth_ms + 15.0
            m2e_list.append(est_m2e)
            turn_logs.append(
                {
                    "file": row["file"],
                    "audio_s": round(len(wav) / 16000.0, 2),
                    "is_fallback": not eot_res.is_complete,
                    "eot_ms": round(eot_res.infer_ms, 1),
                    "stt_ms": round(stt_res.infer_ms, 1),
                    "llm_ttft_ms": round(ttft_ms, 1),
                    "llm_first_clause_ms": round(llm_first_clause_ms, 1),
                    "tts_ms": round(tts_res.synth_ms, 1),
                    "m2e_ms": round(est_m2e, 1),
                }
            )

            if idx % 10 == 0:
                try:
                    out = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        text=True,
                    ).strip()
                    peak_vram = max(peak_vram, int(out.splitlines()[0]))
                except Exception:
                    pass

        await llm.close()
        return m2e_list, stt_list, ttft_list, tts_list, peak_vram, turn_logs

    m2e_list, stt_list, ttft_list, tts_list, peak_vram, turn_logs = asyncio.run(_run_all())
    slowest_5 = sorted(turn_logs, key=lambda x: x["m2e_ms"], reverse=True)[:5]
    print("\n[eval] 5 slowest E2E turns:")
    for t in slowest_5:
        print(
            f"  {t['file']} ({t['audio_s']}s) fallback={t['is_fallback']} | "
            f"eot={t['eot_ms']}ms stt={t['stt_ms']}ms llm_ttft={t['llm_ttft_ms']}ms "
            f"llm_clause={t['llm_first_clause_ms']}ms tts={t['tts_ms']}ms -> m2e={t['m2e_ms']}ms"
        )
    return {
        "turns": len(m2e_list),
        "m2e_p50_ms": round(float(np.percentile(m2e_list, 50)), 2) if m2e_list else 0.0,
        "m2e_p95_ms": round(float(np.percentile(m2e_list, 95)), 2) if m2e_list else 0.0,
        "stt_p50_ms": round(float(np.percentile(stt_list, 50)), 2) if stt_list else 0.0,
        "stt_p95_ms": round(float(np.percentile(stt_list, 95)), 2) if stt_list else 0.0,
        "llm_ttft_p50_ms": round(float(np.percentile(ttft_list, 50)), 2) if ttft_list else 0.0,
        "llm_ttft_p95_ms": round(float(np.percentile(ttft_list, 95)), 2) if ttft_list else 0.0,
        "tts_first_p50_ms": round(float(np.percentile(tts_list, 50)), 2) if tts_list else 0.0,
        "peak_vram_mib": peak_vram,
        "slowest_5": slowest_5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run headless Voice AI benchmarks.")
    parser.add_argument("--profile", choices=["hybrid-gpu", "cpu"], default="hybrid-gpu")
    parser.add_argument("--limit", type=int, default=100, help="Max clips per dataset (default 100)")
    parser.add_argument("--llama-url", type=str, default=None, help="Live llama-server URL for E2E turn eval")
    parser.add_argument("--e2e-limit", type=int, default=50, help="Number of clean_latency turns for live E2E")
    args = parser.parse_args()

    vad = SileroVAD()
    eot = SmartTurnEOT()
    tts = PiperTTS()
    effective_profile = args.profile
    if args.profile == "cpu":
        stt = WhisperSTT(DEFAULT_STT_MODEL_CPU, device="cpu", compute_type="int8")
    else:
        gpu_model = os.getenv("STT_MODEL_PATH", str(DEFAULT_STT_MODEL_GPU))
        stt = WhisperSTT(gpu_model, device="cuda", compute_type="int8")
        if stt.actual_device != "cuda":
            effective_profile = "cpu-fallback"

    t0 = time.perf_counter()
    report = {
        "requested_profile": args.profile,
        "profile": effective_profile,
        "stt_device": stt.actual_device,
        "tts": eval_tts(tts),
        "orchestration": eval_orchestration_overhead(),
        "noise": eval_noise_false_barge_in(vad, limit=args.limit),
        "eot": eval_eot(eot, limit=args.limit),
        "indian_english_wer": eval_indian_english_wer(stt, limit=args.limit),
        "fsm_barge_in": eval_fsm_barge_in_synthetic(),
        "total_eval_s": round(time.perf_counter() - t0, 2),
    }
    if args.llama_url:
        report["live_e2e"] = eval_live_e2e_turns(eot, stt, tts, args.llama_url, limit=args.e2e_limit)
    report["total_eval_s"] = round(time.perf_counter() - t0, 2)
    stt.close()

    out_json = Path("benchmarks/eval_report.json")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    e2e_line = ""
    if "live_e2e" in report:
        e = report["live_e2e"]
        e2e_line = (
            f"- **Live E2E ({e['turns']} turns via `{args.llama_url}`):** "
            f"M2E p50={e['m2e_p50_ms']} ms / p95={e['m2e_p95_ms']} ms, "
            f"STT p50={e['stt_p50_ms']} ms, LLM TTFT p50={e['llm_ttft_p50_ms']} ms, "
            f"TTS p50={e['tts_first_p50_ms']} ms, Peak VRAM={e['peak_vram_mib']} MiB\n"
        )

    md = (
        f"# Headless Benchmark Report ({effective_profile})\n\n"
        f"- **STT Device:** `{report['stt_device']}` (requested `{args.profile}`)\n"
        f"{e2e_line}"
        f"- **Piper 5-word TTFA:** {report['tts']['mean_5word_ttfa_ms']} ms (RTF {report['tts']['mean_rtf']})\n"
        f"- **Orchestration Overhead:** p50={report['orchestration']['p50_ms']} ms, p95={report['orchestration']['p95_ms']} ms\n"
        f"- **Noise False-Barge-In ({report['noise']['clips']} clips):** {report['noise']['false_barge_in_rate']*100:.2f}%\n"
        f"- **Smart Turn v3.2 EOT ({report['eot']['clips']} clips):** acc={report['eot']['accuracy']*100:.2f}%, "
        f"false-interrupt={report['eot']['false_interruption_rate']*100:.2f}%, p50={report['eot']['p50_infer_ms']} ms\n"
        f"- **Indian English WER ({report['indian_english_wer']['clips']} clips):** {report['indian_english_wer']['wer']*100:.2f}%, "
        f"p50={report['indian_english_wer']['p50_stt_ms']} ms, p95={report['indian_english_wer']['p95_stt_ms']} ms\n"
        f"- **FSM Barge-In (100 events):** Duck p95={report['fsm_barge_in']['duck_p95_ms']} ms, "
        f"Hard-Stop p95={report['fsm_barge_in']['hard_stop_p95_ms']} ms\n"
    )
    Path("benchmarks/eval_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
