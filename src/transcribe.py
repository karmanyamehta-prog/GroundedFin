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

Usage: python src/transcribe.py AUDIO --ticker NVDA [--model medium.en] [--start S --dur D]

NOTE: the Tesla dev transcript was made with an older Tesla-specific prompt that
contained example numbers; that is recorded as a limitation (it may have biased
number transcription). The NVIDIA test call uses the vocabulary-only prompt.
"""

import argparse
import json
import os
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT_DIR = os.path.join(ROOT, "data", "transcripts")

# Whisper treats the prompt as "previous text": it nudges spelling of names and
# number STYLE. Review finding (24 Nov): the old prompt was Tesla-only and
# contained numbers close to the real Q3 values, which could bias what Whisper
# hears and leaks into the test call. Now: per-company VOCABULARY only, no numbers.
VOCAB = {
    "TSLA": "Tesla, Model Y, Cybertruck, Cybercab, Robotaxi, Optimus, Megapack, Powerwall, FSD, Supercharger",
    "NVDA": "NVIDIA, data center, Blackwell, Hopper, Rubin, NVLink, InfiniBand, Spectrum-X, CUDA, GeForce, DGX",
    "MSFT": "Microsoft, Azure, Microsoft Cloud, Intelligent Cloud, Copilot, Office 365, LinkedIn, Xbox, Dynamics",
    "AAPL": "Apple, iPhone, iPad, Mac, Apple Watch, AirPods, App Store, Apple Intelligence, wearables",
    "AMZN": "Amazon, AWS, Prime, Alexa, third-party seller services, advertising, North America, International",
}
GENERIC = ("Earnings call. Revenue, gross margin, operating income, operating expenses, free cash flow, "
           "capex, GAAP, non-GAAP, EPS, year over year, sequentially, guidance.")


def initial_prompt(ticker=None):
    return (VOCAB.get(ticker, "") + ". " if ticker else "") + GENERIC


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


def transcribe(audio, model_name="medium.en", start=None, dur=None, threads=4, ticker=None):
    from faster_whisper import WhisperModel

    samples = load_audio(audio, start, dur)
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    t0 = time.time()
    segs, info = model.transcribe(samples, language="en", beam_size=5, vad_filter=True,
                                  initial_prompt=initial_prompt(ticker),
                                  condition_on_previous_text=False)
    out = [{"start": round(s.start + (start or 0), 2), "end": round(s.end + (start or 0), 2),
            "text": s.text.strip()} for s in segs]   # generator: decoding happens here
    elapsed = time.time() - t0
    return {"audio": os.path.basename(audio), "model": model_name, "initial_prompt": initial_prompt(ticker),
            "duration_s": round(info.duration, 1), "elapsed_s": round(elapsed, 1),
            "realtime_factor": round(elapsed / info.duration, 3), "segments": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--model", default="medium.en")
    ap.add_argument("--ticker", help="company ticker, selects the vocabulary prompt (e.g. NVDA)")
    ap.add_argument("--start", type=float)
    ap.add_argument("--dur", type=float)
    ap.add_argument("--out", help="output json path (default: data/transcripts/<stem>.<model>.json)")
    a = ap.parse_args()
    res = transcribe(a.audio, a.model, a.start, a.dur, ticker=a.ticker)
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.audio))[0]
    suffix = f".clip{int(a.start or 0)}" if (a.start is not None or a.dur is not None) else ""
    out = a.out or os.path.join(OUT_DIR, f"{stem}{suffix}.{a.model}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(f"{a.model}: {res['duration_s']}s audio in {res['elapsed_s']}s "
          f"(x{res['realtime_factor']} real time), {len(res['segments'])} segments -> {out}")
