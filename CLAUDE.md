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

## Current status
Done:
- `src/edgar_fetch.py`: ran 21 Nov 2026; 20 filings (1 10-K + 3 10-Q per company) in data/filings/ (git-ignored; re-run to regenerate).
- `src/parse_filing.py`: dei XBRL metadata (fiscal year/period, period end), Part/Item tracking (works for Amazon headings-in-tables, MSFT running headers, TOC), tables with merged $/%/) cells, units, column periods. 768 data tables; 92% have every column labelled (rest: irregular equity/debt/dividend tables, header text kept in header_notes).
- `src/chunk.py`: 10,215 chunks (3,755 text, median ~940 chars; 6,460 table-row sentences) + 768 parent tables, each with a context header.
- `src/retrieval_demo.py`: TF-IDF chunk+retrieve baseline on a synthetic fictional filing. Ran; 2 of 4 top-1 results wrong.
- `docs/GroundedFin_Project_Card.pdf`.
- `docs/LITERATURE_REVIEW.md` (42 arXiv-verified references, design decisions D1-D4).
- `src/judge.py`: Gemini/OpenRouter judge, strict JSON, quote check, disk cache, free-tier pacing. Smoke test 5/5 on synthetic claims with gemini-3.5-flash-lite (same claims used to write rules A/B, so not an accuracy result).

- `src/index.py`: BM25 + Chroma (10,215 vectors, ~7 min on 4 CPU cores).
- `src/retrieve.py`: hybrid (dense via LlamaIndex ChromaVectorStore + BM25, RRF k=60), metadata filters, table_row -> parent table for the judge.
- `eval/retrieval_check.py`: 12 call-style Tesla Q3 claims (written while reading gold chunks: friendly conditions). Hybrid + ticker/FY/quarter filter: hit@1 0.92, hit@5 0.92, MRR 0.93. Dense 0.83/0.92, BM25 0.58/0.92. Without period filter hybrid hit@1 drops to 0.67. Miss: "revenue roughly 28 billion" (rank 7): rounded spoken number vs "$28.05 billion"/"28,046" in filing -> numeric normalisation is the open issue.
- `src/transcribe.py`: benchmark on 3-min clip (4 CPU, int8): small.en x0.21 real time, medium.en x0.46, large-v3-turbo x0.26.

- Full call: medium.en, 59 min audio in 24 min, 822 segments. `src/claims.py`: 406 sentences -> 124 candidates -> 45 claims (16 forward-looking).
- `src/pipeline.py` on 45 claims (gemini-3.5-flash-lite): 36 ungrounded, 3 contradicted, 4 grounded, 2 partial. Most call claims are operational metrics absent from 10-Qs (FSD subs, robotaxi miles, backlog).
- Claude's (not owner's) reading of the first run's 4 contradicted verdicts: all 4 look wrong (Semi launch is mentioned in Q3 10-Q; energy margin 20.4%->33.1% is Q2->Q3 sequential and grounded; $30B vs a different $1.5B facility should be ungrounded; "megapod" was an analyst question). Extraction fixes applied for the last; flash-lite still drops "sequentially".
- Parser fix: mixed-width tables (8-value $/% change rows + 4-value margin rows) now get per-row column labels; 91% of table rows labelled. Retrieval check after fix: hybrid hit@1 0.83 (was 0.92; the changed claim's new top-1 is also an operating-cash-flow passage the narrow gold set doesn't accept), hit@5 0.92.
- `app/streamlit_app.py`: playback (simulated live, audio seek per claim, evidence panel), live "check a claim" tab. Screenshot: docs/app_playback_screenshot.png.
- `eval/make_label_sheet.py` (blind: no judge verdicts), `eval/run_eval.py` (accuracy, macro-F1, kappa, confusion, per type). Blank sheet: eval/labels_tesla_q3_2026_call.medium.en.csv.

- Judge comparison on identical evidence (Tesla Q3 dev claims), judge-vs-judge agreement (NOT accuracy):
  - Flash-Lite vs Nemotron (free, different family): n=43 (2 Nemotron errors excluded), agreement 0.88, kappa 0.71. Nemotron: Semi production = grounded (Flash-Lite: contradicted).
  - Flash-Lite vs Gemini 3.5 Flash (completed 22 Nov after quota reset): n=45, agreement 0.96, kappa 0.86. Flash calls the $30B borrowing claim ungrounded (Flash-Lite: contradicted); both still call the 20.4%->33.1% energy claim contradicted. Same-family judges share that error; the different-family judge (Nemotron) diverges more (kappa 0.71).

- D1: `src/xbrl_facts.py` (19,945 facts from 20 filings -> data/xbrl/facts.jsonl), `src/numeric_check.py` (LLM spec -> deterministic compute/compare with stated-precision tolerance; quarter cash flows derived from YTD), `eval/test_numeric_check.py` 13/13 developer tests. Integrated in `src/pipeline.py` + app (trace shown, override flagged). Tesla Q3 run: 4 XBRL matches (energy margin 20.4->33.1, services margin 14.1->15.9, FCF >1.5B = 1.531B, cash+investments >45B = 45.45B), 41 not checkable; final verdicts 34 ungrounded, 7 grounded, 2 contradicted, 2 partial. A false mismatch (Bitcoin gain read as net income) was found and fixed by the component/driver rule.

- Dev labels (eval/labels_tesla_q3_2026_call.medium.en.csv): Claude drafts, label_source=claude_draft, scope = Tesla Q2+Q3 10-Qs, arithmetic on filed facts counts as support. 12 grounded, 3 partial, 30 ungrounded, 0 contradicted. Notable: $30B borrowing = $20B term loan + $10B revolvers (Sept 2026) -> grounded; Bitcoin +288M and SpaceX -142M only in XBRL; auto margin ex-credits computable (16.28% -> 18.06%).
- `eval/run_eval.py` vs draft labels after review fixes (labels: 11 grounded, 4 partial, 30 ungrounded; dev set, optimistic for D1):
  FINAL Flash-Lite + XBRL: acc 0.80 (95% CI 0.67-0.91), baseline 0.67, non-majority 7/15 = 0.47, macro-F1 (3 present classes) 0.64, kappa 0.56.
  Flash-Lite alone 0.76 (CI 0.62-0.87), non-majority 0.33, kappa 0.45 | Flash alone 0.78, 0.33, kappa 0.46 | Nemotron alone (n=43) 0.70, 0.38, kappa 0.34 (its baseline 0.70).
  Every judge 'contradicted' verdict was wrong vs labels. Main remaining misses: multi-hop/derived facts (opex sequential direction, Bitcoin from YTD, capex guidance change across two filings) judged ungrounded; XBRL match overrides to grounded even when the claim adds an unverifiable qualifier ("all-time high" -> label partial).

- Review fixes (24 Nov): numeric checker: exact/unique-closest segment resolution with one documented alias (TSLA automotive -> AutomotiveRevenuesMember), revenue+cost share one member; unstated basis -> mismatch only if both bases computed; less_than vs nearly; unit must fit metric; YTD by fiscal length (no AMZN TTM); quarter derivation only same-concept pairs one quarter apart; no per-share derivation; FCF only TSLA/MSFT; spec cache key includes schema. `eval/test_numeric_check.py` 33/33 (21 deterministic incl. NVDA/MSFT/AMZN/AAPL + 12 LLM). Tesla rerun unchanged: 4 XBRL matches.
  Retrieval in the PIPELINE setting (call scope Q2+Q3): hybrid hit@1 0.67, hit@5 0.92, MRR 0.79; gold reaches judge 11/12; 3 of 4 misses beaten by the Q2 filing's version of the same sentence. (ticker+FY+quarter: 0.83/0.92/0.89.)
  App: ERROR rows, main run default, live tab = judge + XBRL + same combine rule, errors caught (AppTest: all 3 files x 45 claims, 0 crashes). Pipeline per-claim error capture; UTF-8 on every open(); README rewritten; requirements-lock.txt (Linux/3.13 tested only).
  Known remaining: Tesla transcript made with old numeric Whisper prompt; MSFT running-header item-label flips and some glued column labels ("EndedMarch") in parse_filing; requirements untested on Windows/3.10; XBRL match ignores extra unverifiable qualifiers (85.0 'all-time high'; owner decision pending).

Not started: owner review of labels, NVIDIA test call, Q&A mode, MiniCheck, evaluation report.

## Next action
1. Owner reviews Claude's draft labels (eval/labels_tesla_q3_2026_call.medium.en.csv), sets label_source=owner per row.
2. Owner downloads NVIDIA Q2 FY2027 call audio -> run the FROZEN pipeline once on it (test set) with `--ticker NVDA`; label blind.
3. Pending owner decisions: XBRL match + unverifiable qualifier -> partial?; extend XBRL to direction-only claims?
4. Q&A mode; MiniCheck stretch; evaluation report.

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
