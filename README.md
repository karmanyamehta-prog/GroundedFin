# GroundedFin: A Faithfulness-Audited RAG System for Financial Filings Question Answering

Checks what executives say on earnings calls against what the company filed with the SEC.

**Pipeline:** call audio → Whisper transcript → self-contained claims → hybrid retrieval over 10-K/10-Q filings → LLM judge → deterministic XBRL arithmetic check → Streamlit dashboard with simulated live playback.

**Q&A mode:** question → answer from the filings (generator: NVIDIA Nemotron) → answer split into atomic claims → each claim audited with the same pipeline (auditor: Gemini, a different model family) → transparency report with a groundedness score.

Full write-up: [`docs/REPORT.md`](docs/REPORT.md) (also `docs/REPORT.pdf` / `.docx`).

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
| Dashboard playback only (uses committed results) | `pip install -r app/requirements.txt` | ~0.4 GB |
| Full pipeline | `requirements.txt` + `requirements-ml.txt` (CPU torch first: `pip install --index-url https://download.pytorch.org/whl/cpu torch`) + ffmpeg on PATH | several GB |

Tested versions: `requirements-lock.txt` (Linux, Python 3.13). Not yet tested on Windows/Python 3.10.

## Deploy the dashboard (Streamlit Community Cloud, free)

The playback and saved Q&A views read the committed results in `data/claims/` and `data/qa/`, so the cloud app needs only Streamlit (`app/requirements.txt`).

1. Sign in at share.streamlit.io with the GitHub account that owns this repository.
2. **Create app**, then choose repository `karmanyamehta-prog/GroundedFin`, branch `main`, main file `app/streamlit_app.py`.
3. Deploy. The "Check a claim" and live Q&A tabs show a notice that they need the full ML install; this is expected on the free cloud tier. The audio player appears only where `data/audio/` exists (audio is not committed).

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
python src\qa.py "What was revenue this quarter?" --ticker NVDA --fy 2027 --fp Q2
streamlit run app\streamlit_app.py
```
Evaluation: `eval\retrieval_check.py`, `eval\test_numeric_check.py`, `eval\make_label_sheet.py`, `eval\run_eval.py`, `eval\compare_judges.py`, `eval\run_qa_eval.py`, and `eval\make_report_assets.py` (recomputes every number and figure in the report).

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
| `src/qa.py` | Q&A mode: answer, split into claims, audit each, transparency report |
| `app/streamlit_app.py` | Dashboard |
| `docs/LITERATURE_REVIEW.md` | 42 verified references |

## Status and honest caveats (2 Dec 2026)

Results, with confidence intervals and all caveats, are in `docs/REPORT.md` (generated from the result files by `eval/make_report_assets.py`). In short:

- The dev-call labels (`eval/labels_*.csv`) are **drafts written by an LLM** (`label_source=claude_draft`), not blind and not yet reviewed by the author. Results against them are agreement with an LLM's labels, not human validation.
- Tesla dev call (45 claims): full system 0.84 accuracy (95% CI 0.73-0.93) against a 0.67 majority baseline (0.80 before two rules that were tuned on this same call).
- Q&A benchmark (16 questions): 4/4 unanswerable questions declined; 6/12 answerable questions answered correctly (the rest declined after retrieval misses); the audit flagged 6/6 planted wrong figures with no false flags.
- No held-out test call was run (prepared for NVIDIA Q2 FY2027; audio not available).
- The Tesla transcript was made with an earlier Whisper prompt containing example numbers (fixed for new calls).
- About 45 short verbatim sentences from the call are committed (claims/labels) for research purposes; the full transcript and audio are not.
