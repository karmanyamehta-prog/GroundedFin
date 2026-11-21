"""
transcribe.py - earnings-call audio -> timestamped transcript (Whisper).

Engine: faster-whisper = the same OpenAI Whisper weights (Radford et al. 2022)
run through CTranslate2 with int8 quantisation: several times faster on CPU
than the reference `openai-whisper` package, and it does not need PyTorch
(important for low-disk laptops).

Output: data/transcripts/<audio stem>.<model>.json
  {"audio": ..., "model": ..., "duration_s": ..., "elapsed_s": ...,
   "segments": [{"start": s, "end": s, "text": "..."}]}

Numbers are the main risk: ASR may write "twenty eight billion" vs "$28
billion", or mishear "fifteen" / "fifty". The initial prompt below nudges
Whisper toward the written-number style and the domain vocabulary.

Usage: python src/transcribe.py AUDIO [--model small.en] [--start S --dur D]
"""

import argparse
import json
import os
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT_DIR = os.path.join(ROOT, "data", "transcripts")

# Whisper uses the prompt as "previous text": style + vocabulary hints.
INITIAL_PROMPT = ("Tesla earnings call. Revenue was $28.0 billion, gross margin 18.0%, "
                  "operating income, free cash flow, capex, deliveries, Cybertruck, "
                  "Model Y, energy storage, Megapack, FSD, robotaxi, Optimus, GAAP, non-GAAP, EPS.")


def load_audio(path, start=None, dur=None, sr=16000):
    """Decode any audio file to 16 kHz mono float32 with ffmpeg.
    (faster-whisper's own loader uses PyAV, whose newer versions broke its API.)
    Needs ffmpeg on PATH (Windows: install ffmpeg and add its bin folder to PATH)."""
    import subprocess

    import numpy as np
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start:
        cmd += ["-ss", str(start)]
    if dur:
        cmd += ["-t", str(dur)]
    cmd += ["-i", path, "-f", "s16le", "-ac", "1", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def transcribe(audio, model_name="small.en", start=None, dur=None, threads=4):
    from faster_whisper import WhisperModel

    samples = load_audio(audio, start, dur)
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    t0 = time.time()
    segs, info = model.transcribe(samples, language="en", beam_size=5, vad_filter=True,
                                  initial_prompt=INITIAL_PROMPT,
                                  condition_on_previous_text=False)
    out = [{"start": round(s.start + (start or 0), 2), "end": round(s.end + (start or 0), 2),
            "text": s.text.strip()} for s in segs]   # generator: decoding happens here
    elapsed = time.time() - t0
    return {"audio": os.path.basename(audio), "model": model_name,
            "duration_s": round(info.duration, 1), "elapsed_s": round(elapsed, 1),
            "realtime_factor": round(elapsed / info.duration, 3), "segments": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default="small.en")
    ap.add_argument("--start", type=float)
    ap.add_argument("--dur", type=float)
    ap.add_argument("--out", help="output json path (default: data/transcripts/<stem>.<model>.json)")
    a = ap.parse_args()
    res = transcribe(a.audio, a.model, a.start, a.dur)
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.audio))[0]
    suffix = f".clip{int(a.start or 0)}" if (a.start is not None or a.dur is not None) else ""
    out = a.out or os.path.join(OUT_DIR, f"{stem}{suffix}.{a.model}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"{a.model}: {res['duration_s']}s audio in {res['elapsed_s']}s "
          f"(x{res['realtime_factor']} real time), {len(res['segments'])} segments -> {out}")
