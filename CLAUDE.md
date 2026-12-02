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
- (21 Nov 2026) **Zero budget: free APIs only.** Owner will not pay for API credits.
  - Primary judge: **Google AI Studio free tier**, `gemini/gemini-3.5-flash-lite` (fast, available). Larger Gemini Flash models returned 503 "high demand" on the free tier on 21 Nov; `gemini-2.5-flash` is closed to new users.
  - Alternative judge (different family): OpenRouter `:free` models, e.g. `nvidia/nemotron-3.5-super-vl:free`. OpenRouter account has $0 credits; paid models return 402.
  - In cloud sessions both keys are injected by the network proxy: run with `GEMINI_API_KEY=proxy-injected` / `OPENROUTER_API_KEY=proxy-injected`. Locally, keys go in `.env`.
  - Free-tier Gemini prompts may be used by Google: only public SEC data goes to it.
- (21 Nov 2026) **Labelling rules** (also in the judge prompt):
  - Rule A: claim broader than evidence (drops a qualifier, e.g. "zero debt" vs "no long-term debt") -> **partial**.
  - Rule B: right figure, wrong period/unit/basis -> **contradicted**.
- (21 Nov 2026) D1 deterministic XBRL numeric check: **yes**. D2 hybrid BM25+dense retrieval: **yes**. D3 stretch checker: **MiniCheck** (replaces DeBERTa-MNLI). D4 **Whisper is in the review demo**; if time runs short, D1 slips past the review, not Whisper.
- (21 Nov 2026) **Tables: row sentences + parent table** (parent-document retrieval): each table row is indexed as one self-contained sentence (context header + title + units + column periods); the judge receives the full parent table from data/chunks/tables.jsonl.
- (21 Nov 2026) **Demo call: Tesla Q3 2026** (matches Tesla 10-Q Q3 FY2026, period ended 30 Sep 2026). **Owner downloads the audio** and uploads it.
- (21 Nov 2026) **Embeddings: BAAI/bge-small-en-v1.5** (owner's choice). Query prefix per BGE convention.
- (21 Nov 2026) **ASR: faster-whisper** (same Whisper weights, CTranslate2 int8, no PyTorch). Audio decoded by ffmpeg to numpy (faster-whisper's PyAV loader breaks on new PyAV). Model: **medium.en** chosen by Claude after a 3-min clip comparison (all 3 models identical on numbers; medium fewest misleading word errors, e.g. turbo wrote "tariff-free funds" for "tariff refunds"). Owner may override.
- (21 Nov 2026) Call audio: Tesla Q3 2026, 59 min, from owner's Google Drive share; stored in data/audio/ (git-ignored).
- (21 Nov 2026) **Claims: rule filter + LLM rewrite** (FActScore-style); original sentence + timestamps kept. Context before AND after each batch.
- (21 Nov 2026) **Call scope: current filing + previous filing** (`retrieve.call_scope`), so sequential (QoQ) claims are checkable.
- (21 Nov 2026) **Dev/test split (owner accepted Claude's recommendation):** Tesla Q3 2026 call = DEVELOPMENT set (owner labels it; prompts may be tuned on it). A second call = held-out TEST set, scored once with frozen prompts: **NVIDIA Q2 FY2027** (shifted fiscal year, hardest temporal case). Owner downloads its audio.
- (21 Nov 2026) Do NOT tune the judge prompt on the TEST claims. Tuning on dev labels only after the owner has labelled them.
- (21 Nov 2026) **Laptop demo:** processed claims/verdicts in data/claims/ are committed (rest of data/ ignored; full transcript and audio NOT committed: copyright caution). `requirements-app.txt` (~400 MB) runs the playback tab; live tab degrades gracefully without ML deps. Laptop needs ~0.5 GB free.
- (21 Nov 2026) **Judge comparison** on identical evidence via eval/compare_judges.py: gemini-3.5-flash-lite (default), nvidia/nemotron-3.5-super-vl:free (different family), gemini-3.5-flash (free tier: 30-60 s/call; hangs >90 s in strict-schema mode, so run with JUDGE_JSON_MODE=json_object JUDGE_TIMEOUT_S=180).
- (24 Nov 2026) **D1 XBRL check design (owner decisions):** facts come from the inline XBRL inside our filings (includes segment facts; SEC companyfacts API not used). A definite arithmetic result **overrides** the LLM judge (match -> grounded, mismatch -> contradicted); judge verdict kept as `judge_verdict` and shown. Safety rules (Claude): not_checkable (never mismatch) for adjustments ("excluding credits", non-GAAP), for numbers describing a component/driver rather than the metric, for forward-looking claims, and for metrics outside the catalogue. Unstated comparison basis: test sequential and YoY, report which matched.
- (24 Nov 2026) **Owner asked Claude to label the dev claim sheet.** Claude's labels are drafts (`label_source=claude_draft`, not blind: Claude had seen all judges' verdicts). Owner should review/correct; until then report results as LLM-label agreement, not human validation.
- (24 Nov 2026) **Independent review (separate agent) + fixes, owner said "go ahead with all three, use your recommendations":**
  1. Numeric checker bugs fixed (see status). 2. Prompts de-leaked and FROZEN before the NVIDIA test call (Whisper: per-ticker vocabulary, no numbers, default medium.en; claims/spec prompts: generic examples). Tesla dev claims NOT re-extracted (labels refer to them). 3. Honest reporting: majority baseline, bootstrap CI, non-majority accuracy, macro-F1 over present classes; retrieval headline = pipeline call scope.
  Label decisions (Claude's recommendation, owner accepted): 98.0 -> partial, 99.0 grounded (with caveats), 19.0 partial. No period-boost added to retrieval (would be tuning on 12 claims).
- (21 Nov 2026) SEC contact: owner's college email, stored only in `.env`.
- (21 Nov 2026) **Orchestration: plain Python for chunk/retrieve/judge + a thin LlamaIndex layer** for the Chroma retriever wrapper.
- (21 Nov 2026) **Next review is ~1 week away (~28 Nov 2026).** Prioritise a demoable text pipeline.
- Do not use "FinGround" as a title: an arXiv paper with that name exists (2604.23588). See docs/LITERATURE_REVIEW.md.
- One grounding method first: **LLM-as-judge**, hosted API, temperature 0, strict JSON schema. Model choice is a hypothesis; validate on a hand-labeled set and test at least one alternative judge.
- Stretch: MiniCheck as a second grounding method plus a judge-vs-checker disagreement analysis (was DeBERTa-MNLI; changed 21 Nov).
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

## Current status (2 Dec 2026, submission state)
Everything below is implemented, run, committed. Numbers are generated by `eval/make_report_assets.py` into `eval/results_summary.json` and `docs/REPORT.md/.docx/.pdf` (edit `docs/report_template.md`, never REPORT.md).
- Data: 20 filings; 10,215 chunks (3,755 text, 6,460 table rows) + 768 parent tables; 19,945 inline-XBRL facts.
- Pipeline: hybrid retrieval (BM25 + bge-small/Chroma via LlamaIndex, RRF, call scope = this + previous filing); faster-whisper medium.en; claims (filter + LLM rewrite); LLM judge (Gemini Flash-Lite); deterministic XBRL check that overrides the judge; Q&A mode (`src/qa.py`: Nemotron generator, Gemini auditor, per-claim audit, groundedness score); Streamlit app with 3 tabs (playback, check a claim, Q&A audit), cloud-ready via `app/requirements.txt`.
- XBRL checker rules (all with regression tests in `eval/test_numeric_check.py`: 59 deterministic + 15 end-to-end = 74/74): exact or unique-closest segment resolution (closest may confirm, never contradict; alias TSLA automotive); revenue+cost share one member; unstated basis -> mismatch only if both bases computed and differ; YTD/FY compared with same-length prior-year period; declines compared by magnitude with a negative-sign requirement; direction-only claims by sign (flat: +/-2% amounts, +/-0.5 pt margins); matched figures + unverifiable qualifier -> partial; forward-looking, adjustments, drivers, absolute changes, unfitting units, FCF outside TSLA/MSFT -> not_checkable; deterministic `verify_spec` guards (basis words, forward words, full-year words on 10-K, decline words, loss words, absolute-change words).
- Dev call (Tesla Q3 2026, 45 claims) vs Claude DRAFT labels (11 grounded, 4 partial, 30 ungrounded): final 0.84 (CI 0.73-0.93), baseline 0.67, non-majority 9/15, kappa 0.67; before the 2 Dec rules 0.80 / 7/15 / 0.56 (computed from git commit f5d076f). Judges alone: Flash-Lite 0.76, Flash 0.78, Nemotron 0.70 (n=43). Every judge 'contradicted' verdict was wrong. The 2 Dec rules were tuned against draft labels (deviation from the plan; disclosed in the report).
- Retrieval (12 claims, pipeline call scope): hybrid hit@1 0.67, hit@5 0.92, gold reaches judge 11/12.
- Q&A benchmark (16 questions, `eval/qa_questions.csv`): 6/12 answerable correct (all 6 misses are refusals caused by retrieval misses), 4/4 traps declined, 0 false flags on correct answers (2/6 before two checker fixes found by this benchmark), audit sensitivity 6/6 planted wrong figures flagged. After-fix Q&A numbers are no longer held-out.
- Two independent reviews by separate agents (24 Nov, 2 Dec); all verified findings fixed or disclosed.
- Label 95.0 note corrected (SpaceX -142M is also in the Q3 10-Q text, chunk c009828).

Known limitations (in the report): labels are unreviewed LLM drafts; no held-out test call (NVIDIA Q2 FY2027 prepared, no audio); Tesla transcript made with an older numeric Whisper prompt; no diarisation; small samples; parser imperfections on some MSFT headers/column labels; requirements untested on Windows/Python 3.10.

## Next action (owner)
1. Review the draft labels (eval/labels_tesla_q3_2026_call.medium.en.csv), set label_source=owner per row, then `python eval/make_report_assets.py` to regenerate the report.
2. Adapt the "Declaration of AI assistance" in docs/report_template.md to the institution's policy, regenerate.
3. Deploy the dashboard on Streamlit Community Cloud (README section "Deploy").
4. Optional: NVIDIA Q2 FY2027 audio -> run the frozen pipeline once as the held-out test.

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
