import io
import json
from math import gcd
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from datasets import Audio, load_dataset
from scipy.signal import resample_poly

NOISE_CLASSES = {
    "coughing",
    "keyboard_typing",
    "mouse_click",
    "clapping",
    "laughing",
    "door_wood_knock",
}

FIXTURE_CLIPS = [
    ("clean_5s.wav", 5, "Say a normal 1-sentence question."),
    ("hesitation_uhh.wav", 6, "Say: 'I want to cancel my order because... uhhh... it arrived damaged.'"),
    ("backchannel_yeah.wav", 2, "Say: 'yeah' or 'uh-huh'"),
    ("barge_in_stop.wav", 3, "Say: 'Wait, stop, that is not what I meant.'"),
    ("long_15s.wav", 15, "Speak continuously for ~12-15 seconds without stopping."),
]


def decode_and_resample(raw_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        g = gcd(target_sr, sr)
        audio = resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
    return audio


def download_noise(out_dir: Path, limit: int = 100) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"

    print(f"\n[noise] Streaming up to {limit} office/indoor noise clips from ashraq/esc50...")
    ds = load_dataset("ashraq/esc50", split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    count = 0
    with meta_path.open("w", encoding="utf-8") as meta_file:
        for row in ds:
            category = row.get("category")
            if category not in NOISE_CLASSES:
                continue

            audio_info = row.get("audio")
            if not audio_info or not audio_info.get("bytes"):
                continue

            try:
                audio = decode_and_resample(audio_info["bytes"])
            except Exception as e:
                print(f"  Skipping clip: {e}")
                continue

            filename = f"noise_{count:04d}.wav"
            sf.write(out_dir / filename, audio, 16000, subtype="PCM_16")
            meta_file.write(
                json.dumps(
                    {
                        "file": filename,
                        "duration_s": round(len(audio) / 16000, 3),
                        "category": category,
                    }
                )
                + "\n"
            )

            count += 1
            if count % 25 == 0:
                print(f"  Saved {count}/{limit}...")
            if count >= limit:
                break

    print(f"[noise] Done. Saved {count} clips + metadata.jsonl to {out_dir}")


def record_fixtures(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    choice = input("\n[fixtures] Record 5 mic dev fixtures now? (Enter to start, 's' to skip): ").strip().lower()
    if choice == "s":
        print("[fixtures] Skipped.")
        return

    for filename, secs, prompt in FIXTURE_CLIPS:
        input(f"\nPress Enter to record {filename} ({secs}s) -> {prompt}")
        print("  Recording...")
        audio = sd.rec(int(secs * 16000), samplerate=16000, channels=1, dtype="int16")
        sd.wait()
        sf.write(out_dir / filename, audio, 16000, subtype="PCM_16")
        print(f"  Saved {out_dir / filename}")

    print(f"\n[fixtures] Done. All 5 clips saved to {out_dir}")


if __name__ == "__main__":
    download_noise(Path("benchmarks/audio/background_noise"), limit=100)
    record_fixtures(Path("tests/fixtures"))