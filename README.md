# GroundedFin

Checks what executives say on earnings calls against what the company filed with the SEC.

**Pipeline:** call audio → Whisper transcript → self-contained claims → hybrid retrieval over 10-K/10-Q filings → LLM judge → deterministic XBRL arithmetic check → Streamlit dashboard with simulated live playback.

Verdicts: **grounded** (the filing supports it), **partial** (part supported, or the claim says more than the filing), **ungrounded** (the filings neither confirm nor refute it, which is *not* the same as false), **contradicted** (the filing states something incompatible, including the right figure for the wrong period).

Companies: AAPL, MSFT, TSLA, NVDA, AMZN (one 10-K + three 10-Qs each). Development call: Tesla Q3 2026. Held-out test call: NVIDIA Q2 FY2027 (not yet run).

## Setup

Windows (cmd):
```bat
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
copy .env.example .env
notepad .env
```
Fill in `.env`: `SEC_USER_AGENT` (your name and email; SEC requires it) and `GEMINI_API_KEY` (free key from aistudio.google.com/apikey). `.env` is git-ignored.

| What you want to run | Install | Disk |
|---|---|---|
| Dashboard playback only (uses committed results) | `pip install -r requirements-app.txt` | ~0.4 GB |
| Full pipeline | `requirements.txt` + `requirements-ml.txt` (CPU torch first: `pip install --index-url https://download.pytorch.org/whl/cpu torch`) + ffmpeg on PATH | several GB |

Tested versions: `requirements-lock.txt` (Linux, Python 3.13). Not yet tested on Windows/Python 3.10.

## Run

```bat
python src\edgar_fetch.py
python src\parse_filing.py
python src\chunk.py
python src\index.py
python src\xbrl_facts.py
python src\transcribe.py data\audio\CALL.mp3 --ticker TSLA
python src\claims.py data\transcripts\CALL.medium.en.json --ticker TSLA --company "Tesla, Inc." --fy 2026 --fp Q3
python src\pipeline.py data\claims\CALL.medium.en.json
streamlit run app\streamlit_app.py
```
Evaluation: `eval\retrieval_check.py`, `eval\test_numeric_check.py`, `eval\make_label_sheet.py`, `eval\run_eval.py`, `eval\compare_judges.py`.

## Layout

| File | Role |
|---|---|
| `src/edgar_fetch.py` | Download filings from SEC EDGAR |
| `src/parse_filing.py` | HTML → text blocks and tables, with fiscal metadata, section tracking, table units and column periods |
| `src/chunk.py` | Context-headed text chunks, table-row sentences, parent tables |
| `src/index.py`, `src/retrieve.py` | BM25 + bge-small/Chroma (via LlamaIndex), RRF fusion, call scope = call's filing + previous |
| `src/transcribe.py` | faster-whisper (medium.en), per-company vocabulary prompt |
| `src/claims.py` | Rule filter + LLM rewrite into self-contained claims (keeps sentence and timestamps) |
| `src/judge.py` | LLM judge (Gemini free tier / OpenRouter), strict JSON, quote check, cache |
| `src/xbrl_facts.py`, `src/numeric_check.py` | Deterministic arithmetic over inline-XBRL facts; overrides the judge when it can decide |
| `src/pipeline.py` | End-to-end run per call |
| `app/streamlit_app.py` | Dashboard |
| `docs/LITERATURE_REVIEW.md` | 42 verified references |

## Status and honest caveats (24 Nov 2026)

- The dev-call labels (`eval/labels_*.csv`) are **drafts written by an LLM** (`label_source=claude_draft`), not blind, and not yet reviewed by the author. Results against them measure agreement with an LLM's labels, not human validation.
- Tesla dev call (45 claims), against those draft labels: the majority baseline (always "ungrounded") already scores ~0.67. See `CLAUDE.md` for the current numbers, with confidence intervals and non-majority accuracy.
- The XBRL checker was built while looking at dev claims, so its gain on the dev call is optimistic. The NVIDIA test call is the real test.
- The Tesla transcript was made with an earlier Whisper prompt that contained example numbers, which may have biased number transcription. This is fixed for new calls.
- About 45 short verbatim sentences from the call are committed (claims/labels) for research purposes. The full transcript and audio are not committed.
