# CLAUDE.md: GroundedFin

## What this project is
Final-year project (Track B, Applied GenAI). A RAG system over SEC filings (10-K/10-Q) for AAPL, MSFT, TSLA, NVDA, AMZN, with an LLM-as-judge grounding layer. Input: a claim (typed, or a sentence from an earnings-call transcript). Output: retrieved filing evidence, a verdict (grounded / partial / ungrounded), a score, and a reasoning trace. UI: Streamlit, with simulated (not real-time) call playback.

Real-world problem: analysts manually cross-check what executives say on calls against what the company filed. This automates it.

## How to work with the owner (Karmanya)
- He is a data-analyst-background student building his first RAG system and wants to **learn**. Explain the why before writing non-trivial code. Offer options and tradeoffs; **let him decide**. Ask instead of assuming.
- Never assume column names, schema, or filing structure. Inspect real data first and show what you found.
- Direct, concise, structured markdown. No filler.
- Do not cut scope silently. If something is at risk, say so and let him choose.
- **Never fabricate results, metrics, or screenshots.** Only report output from code that actually ran.

## Decisions already made
- (21 Nov 2026) **Scope: both.** Core = claim verification against filings (earnings-call claims, typed claims). Q&A mode reuses retriever + judge: generate answer -> split into atomic claims -> audit each.
- (21 Nov 2026) **Judge provider: OpenRouter** (one key, many models; makes the alternative-judge comparison easy). In cloud sessions the key is injected by the network proxy; code reads `OPENROUTER_API_KEY` from `.env` locally.
- (21 Nov 2026) **Orchestration: plain Python for chunk/retrieve/judge + a thin LlamaIndex layer** for the Chroma retriever wrapper.
- (21 Nov 2026) **Next review is ~1 week away (~28 Nov 2026).** Prioritise a demoable text pipeline.
- Do not use "FinGround" as a title: an arXiv paper with that name exists (2604.23588). See docs/LITERATURE_REVIEW.md.
- One grounding method first: **LLM-as-judge**, hosted API, temperature 0, strict JSON schema. Model choice is a hypothesis; validate on a hand-labeled set and test at least one alternative judge.
- Stretch: DeBERTa-MNLI as a second grounding method plus a judge-vs-NLI disagreement analysis.
- Vector store: ChromaDB. Embeddings: sentence-transformers (can start TF-IDF baseline, already in `src/retrieval_demo.py`).
- Transcription: Whisper, only after the text pipeline works. If time slips, cut audio before cutting RAG quality.
- "Live" call playback is **simulated** (pre-recorded input, claim-by-claim with a delay). No streaming infra.
- Main open risk: numeric and temporal claims (e.g. "revenue grew 12% YoY"). Early evidence: the TF-IDF baseline misranked 2 of 4 synthetic claims. Plan: table-aware chunking, fiscal-period metadata on every chunk, hand-labeled validation.

## Environment constraints (important)
- Windows, Python 3.10, **cmd** (not PowerShell). Use `venv\Scripts\activate.bat`.
- The C: drive was nearly full (about 145 MB free) when installs failed with `[Errno 28] No space left on device`. **Check free disk space before installing `requirements-ml.txt`** (PyTorch needs several GB). Install `requirements.txt` (core) first.
- Project was inside OneDrive. Prefer a non-synced folder for the repo and venv.
- SEC EDGAR requires a descriptive `User-Agent` (name + email) on every request. It is read from `SEC_USER_AGENT` in a git-ignored `.env` (never hardcode contact details; the repo is on GitHub). Keep requests slow (<10/s).
- Claude Code cloud sessions (Linux, Python 3.13) CAN reach sec.gov; the old claude.ai chat sandbox could not.
- Repo: github.com/karmanyamehta-prog/groundedfin (branch `main`).
- Do not put any Eka Care internship data in this repo. Public data only.

## Current status
Done:
- `src/edgar_fetch.py` (143 lines): ticker -> CIK -> filings list -> download. Syntax-checked, **not yet run against live SEC**.
- `src/retrieval_demo.py`: TF-IDF chunk+retrieve baseline on a synthetic fictional filing. Ran; 2 of 4 top-1 results wrong.
- `docs/GroundedFin_Project_Card.pdf`.
- `docs/LITERATURE_REVIEW.md` (42 arXiv-verified references, design decisions D1-D4).

Not started: HTML cleaning/chunking, embeddings + Chroma, judge, labeled set, Whisper, Streamlit UI, evaluation report.

## Next action
1. Check disk space; move repo off OneDrive if needed.
2. `pip install -r requirements.txt`, run `python src\edgar_fetch.py`, inspect 2-3 downloaded files together with the owner.
3. Follow `docs/BUILD_PLAN.md` Week 1 step 2: write `src/parse_filing.py`.

## Target layout
```
src/edgar_fetch.py      ingest
src/parse_filing.py     HTML -> clean text + tables, fiscal-period metadata
src/chunk.py            chunking
src/index.py            embed + Chroma
src/retrieve.py         top-k retrieval
src/judge.py            LLM-as-judge, JSON verdicts
src/transcribe.py       Whisper (later)
app/streamlit_app.py    dashboard
eval/labeled_claims.csv hand-labeled claims (100+)
eval/run_eval.py        agreement, per-claim-type breakdown
```

## Judge output schema (draft)
```json
{"verdict": "grounded|partial|ungrounded|contradicted",
 "score": 0.0,
 "claim_type": "numeric|temporal|qualitative",
 "evidence_quote": "...",
 "reasoning": "..."}
```
