---
title: "GroundedFin: A Faithfulness-Audited RAG System for Financial Filings Question Answering"
subtitle: "Final-Year Project Report (Track B: Applied Generative AI)"
author: "Karmanya Mehta"
date: "December 2026"
---

# Abstract

Executives make verbal claims on earnings calls that analysts must cross-check against what the company filed with the U.S. Securities and Exchange Commission (SEC). Large language models (LLMs) can help, but they also produce fluent claims that the source text does not support. GroundedFin is a retrieval-augmented generation (RAG) system that (1) transcribes an earnings call, extracts self-contained factual claims and checks each against the company's 10-K/10-Q filings, and (2) answers natural-language questions over the filings and audits every claim in its own answer. Each claim receives a verdict (grounded, partial, ungrounded or contradicted), the cited filing evidence and a reasoning trace. The system combines hybrid retrieval (BM25 and dense embeddings with reciprocal rank fusion), an LLM judge with a strict JSON schema, and a deterministic arithmetic checker over the filings' inline XBRL data that overrides the LLM when it can compute the answer. Everything runs on free-tier APIs and a CPU. On a 45-claim development call (Tesla Q3 2026), scored against labels from two independent LLM annotators, the full system reached {{ABS_ACC}} accuracy against a {{ABS_BASE}} majority baseline ({{ABS_ACC_BEFORE}} before two rules that were added after inspecting errors on this same call), and the arithmetic checker corrected LLM errors that all three tested judges shared. In Q&A mode the generator declined all trap questions and the audit flagged every planted wrong figure. The labels are LLM-generated rather than human-validated, the rules were tuned on the development call, and the held-out test call has not yet been run; these limitations are stated wherever results appear.

# 1. Introduction

## 1.1 Problem

Public companies hold quarterly earnings calls in which executives describe results, often with rounded figures, selective comparisons ("up sequentially") and superlatives ("record quarter"). The legally reviewed record is the company's SEC filing (10-Q quarterly, 10-K annual). Equity analysts, journalists and compliance reviewers cross-check the two by hand, which is slow and error-prone. LLM assistants could speed this up, but in finance an ungrounded number or a figure attributed to the wrong period can mislead investors or breach disclosure expectations. The project therefore asks two questions:

1. Can a claim spoken on a call be automatically matched to filing evidence and judged, with an auditable trace?
2. When an LLM answers questions over the same filings, can each statement in its answer be audited the same way?

## 1.2 Objectives

- Ingest SEC filings for five companies (Apple, Microsoft, Tesla, NVIDIA, Amazon) with structure preserved (sections, tables, fiscal periods).
- Transcribe an earnings call and turn it into self-contained, checkable claims.
- Retrieve the right filing evidence for each claim and judge faithfulness, with the verdict, evidence quote and reasoning.
- Verify numeric claims deterministically where possible instead of trusting an LLM's arithmetic.
- Provide a Q&A mode with a per-claim transparency report.
- Validate the judge against labelled claims, compare at least one alternative judge, and report results honestly.
- Deliver a dashboard (Streamlit) with simulated live call playback.

## 1.3 Scope and constraints

Budget was zero: all LLM calls use free tiers (Google AI Studio Gemini; OpenRouter free models). Development ran on a 4-core CPU without a GPU. "Live" playback is simulated from a pre-recorded call. The labelled evaluation covers one development call (45 claims); a held-out test call (NVIDIA Q2 FY2027) is prepared but was not run (no audio was available at the time of writing).

# 2. Related work

A full review with 42 verified references is in `docs/LITERATURE_REVIEW.md`. The project combines three research lines.

**Retrieval-augmented generation.** RAG (Lewis et al., 2020) conditions generation on retrieved passages; dense passage retrieval (Karpukhin et al., 2020) and sentence embeddings (Reimers and Gurevych, 2019; BGE, Xiao et al., 2023) replaced purely lexical retrieval for semantic matching, while exact tokens such as numbers still favour BM25. LLMs use information in the middle of long contexts poorly (Liu et al., 2023), so the judge receives few, well-ranked passages.

**Fact verification and faithfulness.** FEVER (Thorne et al., 2018) defined the SUPPORTED / REFUTED / NOT ENOUGH INFO labels that map onto our grounded / contradicted / ungrounded; "partial" is our extension. NLI-based checkers (SummaC, AlignScore, MiniCheck) and LLM-as-judge (Zheng et al., 2023; G-Eval, Liu et al., 2023) are the two families of checkers. LLM judges show position, verbosity and self-preference biases (Panickssery et al., 2024); Thakur et al. (2024) recommend reporting Cohen's kappa, not only agreement. FActScore (Min et al., 2023) decomposes long text into atomic claims; RAGAS (Es et al., 2023) uses the same idea to score RAG faithfulness.

**Financial documents.** FinQA and TAT-QA show that financial questions need tables plus text and arithmetic; FinanceBench (Islam et al., 2023) shows that retrieval over 10-Ks is hard. Element-based chunking of SEC reports (Jimeno Yepes et al., 2024) beats fixed windows. Recent work verifies LLM-generated numeric claims against filed XBRL facts with deterministic validators (VeriFin, 2026; FinVerify, 2026) and decomposes financial answers into typed atomic claims (FinGround, 2026).

**Gap and positioning.** Existing work verifies LLM-generated answers against filings. We found no system that verifies what executives say on earnings calls against what they filed. GroundedFin addresses that, and reuses the same machinery for an LLM Q&A audit mode.

# 3. Data

| Source | Content | Size |
|---|---|---|
| SEC EDGAR | One 10-K and three 10-Qs per company (AAPL, MSFT, TSLA, NVDA, AMZN), fetched 21 Nov 2026 | 20 filings |
| Parsed filings | Text blocks with Part/Item, 768 financial tables with units and column periods | 10,215 retrieval units (3,755 text chunks, 6,460 table-row sentences) |
| Inline XBRL | Every tagged number with concept, period, unit and segment | 19,945 facts |
| Earnings call | Tesla Q3 2026 call audio (owner-provided) | 59 minutes |
| Labels | 45 claims from the call, labelled against the Q2/Q3 10-Qs | 11 grounded, 4 partial, 30 ungrounded |
| Q&A benchmark | 12 answerable questions (gold from XBRL/filing text) + 4 unanswerable "trap" questions, all five companies | 16 questions |

Inspecting the real filings changed the design. Fiscal calendars differ (NVIDIA's fiscal 2027 Q2 ended 26 July 2026; Microsoft was already in fiscal 2027), so every chunk carries the company's fiscal label and the period-end date taken from the filing's own XBRL metadata. Section headings appear as plain text, inside one-row tables (Amazon) or as repeated running page headers (Microsoft). Tables split "$", "%" and ")" into separate cells, state units in a separate line, and mix row widths (Tesla's cost table has eight-value rows with change columns and four-value margin rows).

# 4. System design

![GroundedFin pipeline](fig_architecture.png){ width=100% }

## 4.1 Filing ingestion and chunking

`parse_filing.py` walks the HTML in document order, lets every Part/Item heading update the current section (which handles tables of contents, Amazon's in-table headings and Microsoft's running headers), and rebuilds tables with merged symbol cells, units and per-row column labels; 91% of table rows carry a period label for every value. `chunk.py` produces two kinds of retrieval unit, each prefixed with a context header (company, form, fiscal period, period end, section): paragraph chunks of up to about 1,200 characters that never cross a section boundary, and one self-contained sentence per table row. A retrieved table row is replaced by its whole parent table before judging (parent-document retrieval).

## 4.2 Hybrid retrieval

Each chunk is embedded with BAAI/bge-small-en-v1.5 (with the BGE query instruction on queries only) into ChromaDB, accessed through LlamaIndex's Chroma vector store, and indexed with BM25. Rankings are fused with reciprocal rank fusion (k = 60). Retrieval is filtered to the company and a call scope: the call's own filing plus the previous one, so sequential (quarter-on-quarter) claims are checkable.

## 4.3 Transcription and claim extraction

faster-whisper runs the Whisper medium.en model with int8 on CPU (59 minutes of audio in 24 minutes). A three-minute clip comparison of three model sizes found identical numbers but fewer misleading word errors with medium.en (large-v3-turbo wrote "tariff-free funds" for "tariff refunds", the filing's own phrase). `claims.py` joins Whisper segments into sentences with timestamps, keeps sentences with numbers or financial terms, and asks the LLM to rewrite each into one to three self-contained claims that name the company, metric, period and comparison basis, keeping every number exactly as spoken. Analysts' questions and forward-looking statements are flagged. The original sentence and timestamps are kept for auditing.

## 4.4 LLM judge

`judge.py` sends the claim and up to four evidence items to the judge at temperature 0 with a strict JSON schema: claim type, reasoning (written before the verdict, after G-Eval), evidence id, a verbatim evidence quote, verdict and score. The code checks that the quote really appears in the evidence, caches every call on disk, paces requests for free-tier limits and records failed calls as ERROR rather than guessing. The labelling rules are written into the prompt: a claim broader than its evidence (for example "zero debt" against "no long-term debt") is partial (Rule A); the right figure attributed to the wrong period, unit or comparison basis is contradicted (Rule B).

## 4.5 Deterministic XBRL arithmetic check

LLM judges accept and reject numbers unreliably (the motivation of VeriFin and FinVerify). `numeric_check.py` splits the work: the LLM only converts a claim into a structured specification (metric, segment, comparison basis, claimed values, unit, qualifier, direction); plain Python then finds the XBRL facts for the right period and segment, computes the metric (for example a segment gross margin from revenue and cost of revenue, a quarter's cash flow from year-to-date figures, free cash flow as operating cash flow minus capital expenditure), and compares within the precision the claim was stated with ("18.1%" means ±0.05 points). A definite match overrides the judge (grounded, or partial if the claim adds wording the figures cannot confirm, such as "all-time high"); a definite mismatch overrides it to contradicted; anything uncertain is "not checkable" and the judge decides. Uncertainty is defined conservatively: undefined adjustments ("excluding credits", non-GAAP), numbers that describe a driver rather than the metric, units that do not fit the metric, segments that do not resolve to exactly one XBRL member, forward-looking statements, and company-specific definitions (free cash flow is only checked where the company defines it as operating cash flow minus capex). When a claim does not say which comparison it means, both the sequential and year-on-year readings are computed; it is contradicted only if both were computable and both differ. Year-to-date and full-year figures are compared only with the same-length period a year earlier. A stated decline ("declined 56%") is checked as a negative change whose magnitude is compared with the claimed number, so qualifiers keep their meaning ("down more than 70%"). Claims that assert only a direction ("operating expenses increased sequentially") are checked by the sign of the computed change. A segment name must resolve to exactly one XBRL member (or the unique closest one); an approximate match may confirm a claim but never contradict it. Deterministic guards correct the LLM specification when the claim's own words show otherwise (no basis words, forward-looking wording, full-year wording on a 10-K, decline wording, "net loss", absolute changes such as "increased $5 billion", which are not checkable); they only ever make the check more cautious.

## 4.6 Q&A mode with transparency report

`qa.py` retrieves evidence for a question, asks a generator from a different model family than the auditor (NVIDIA Nemotron, free tier) to answer using only the excerpts with citations, splits the answer into atomic claims (FActScore-style, with Gemini), and audits each claim with exactly the call-claim pipeline. The report lists each claim with its verdict and evidence and a groundedness score, (grounded + ½·partial) / claims, in the spirit of RAGAS faithfulness.

## 4.7 Dashboard

The Streamlit app has three tabs: call playback (claims appear one by one with a delay, coloured by verdict; selecting one plays the audio from that moment and shows the evidence, reasoning and any arithmetic trace), live claim checking, and Q&A audit (saved benchmark answers, or a live question). The playback and saved-answer views read committed result files, so they run on a lightweight deployment without the ML stack.

![Call playback: the energy-margin claim decided by the XBRL arithmetic check (trace on the right; the audio player seeks to the claim)](app_playback.png){ width=100% }

![Q&A audit: an answer from the generator, split into claims, each audited (here confirmed by the XBRL check)](app_qa.png){ width=100% }

# 5. Evaluation setup

**Claim verification (development call).** The 45 claims extracted from the Tesla Q3 2026 call were labelled against the call's evidence scope (Tesla's Q2 and Q3 2026 10-Qs), with arithmetic on filed figures counting as support and Rules A and B applied. **The labels were produced by two LLM annotators working independently**: the first labelled the claims with access to the filings (and had seen the systems' verdicts during development); the second labelled them blind, without seeing the first set or any system verdicts. They agreed on {{IAA_AGREE}} verdicts (Cohen's kappa {{IAA_KAPPA}}); the disagreement ({{IAA_DIS}}) was resolved by re-checking the filings. The labels were not validated by a human, so every claim-verification number below is agreement with LLM labels, not human validation. Because 30 of 45 labels are "ungrounded", we report accuracy with a 95% bootstrap confidence interval (2,000 resamples), the majority-class baseline, accuracy on the 15 non-majority labels, macro-F1 over the classes present, and Cohen's kappa (Thakur et al., 2024).

**Development vs. test.** The Tesla call is the development set, and its scores are optimistic. Two rules (direction-only claims; a matched figure plus unverifiable wording counts as partial) were added on 2 December after inspecting the system's disagreements with the first annotator's labels on this call, before the labels were independently checked; this departs from the project plan, so both results are reported: before the two rules, {{BEFORE_ROW}}; after them, the figures in Table 6.1. A held-out test call (NVIDIA Q2 FY2027, chosen for its shifted fiscal year) was planned with prompts frozen beforehand; it was not run because the call audio was not available.

**Judges.** Three judges were run on identical claims and evidence: Gemini 3.5 Flash-Lite (main judge), Gemini 3.5 Flash (same family, larger) and NVIDIA Nemotron 3.5 Super (different family), all on free tiers.

**Retrieval.** Twelve call-style claims with gold evidence chunks measure hit@1, hit@5 and MRR@10 under the pipeline's call scope; the claims were written while reading the gold chunks, so conditions are favourable.

**Q&A benchmark.** Sixteen questions over all five companies: twelve answerable (gold values from XBRL facts or filing text) and four "trap" questions whose answers are not in the filings. An answer is correct if it contains the gold figure (within 0.5%, or 0.05 points for percentages); a trap is passed if the system declines. All wrong answers in the benchmark turned out to be refusals, which contain no claims to audit, so the audit layer was also tested directly: in each correct answer the gold figure was replaced by a value about 10% lower in the same format, and only the claim-splitting and audit steps were run (audit sensitivity). False flags on correct answers measure its precision. Two XBRL-checker bugs (guidance compared with actual results, and an annual figure compared with a derived quarter) were found by this benchmark and fixed; the numbers below are after the fix, and the pre-fix run is reported for transparency. Because the fix was informed by these 16 questions, the after-fix Q&A numbers are no longer a held-out measurement.

# 6. Results

## 6.1 Claim verification on the development call

![Claim verification accuracy vs. majority baseline](fig_accuracy.png){ width=100% }

{{CLAIM_TABLE}}

The deterministic check decided {{XBRL_DECIDED}} of 45 claims (the rest were not checkable: no figure or direction, forward-looking, a metric that is not in XBRL, or a driver rather than the metric). Claims decided by the check:

{{XBRL_TABLE}}

Across all three judges, every "contradicted" verdict was wrong against the labels: none of the 45 claims was contradicted by the filings. The two Gemini judges largely agreed with each other (agreement {{AGREE_FF}}, kappa {{KAPPA_FF}}) and shared errors; for example, both read the energy-margin claim "improved from 20.4% to 33.1%" as a year-on-year comparison, although the filed figures show it is the Q2-to-Q3 change. The arithmetic check computed 20.39% and 33.11% from four filed numbers and overrode them. The Nemotron judge, from a different family, disagreed more (agreement {{AGREE_FN}}, kappa {{KAPPA_FN}} with Flash-Lite) and alone judged the Semi-production claim as supported; its overall accuracy was lowest. Agreement between same-family judges can hide shared errors, which supports the Project Card's rule of validating with a different-family judge.

## 6.2 Retrieval

{{RETRIEVAL_TABLE}}

In the pipeline setting hybrid retrieval reached hit@1 {{RET_CS_H1}} and hit@5 {{RET_CS_H5}}; in most claims where the gold chunk was not first, the previous quarter's filing ranked the same sentence higher, and gold evidence still reached the judge for {{RET_REACH}} claims. Restricting to the call's own filing raises hit@1 to {{RET_OWN_H1}} but removes the previous-quarter evidence that sequential claims need; no period boost was tuned on these twelve claims.

## 6.3 Transcription

On a three-minute clip (4 CPU cores, int8), small.en ran at 0.21× real time, medium.en at 0.46× and large-v3-turbo at 0.26×; all three transcribed every number in the clip identically. The full 59-minute call took 24 minutes with medium.en.

## 6.4 Q&A mode with faithfulness audit

{{QA_TABLE}}

## 6.5 Deterministic checker tests

`eval/test_numeric_check.py` contains hand-built specifications for all five companies, including every failure found by the two independent reviews and the Q&A benchmark: {{TESTS_RESULT}}. It also runs end-to-end claims through the LLM specification step (`python eval/test_numeric_check.py`, which needs an API key). These are developer tests written alongside the code: they show the logic works on known cases, not accuracy on unseen claims.

# 7. Discussion

**The arithmetic check matters most where LLM judges are weakest.** Every judge mis-handled comparison bases and derived figures (a quarter's cash flow from year-to-date statements, a segment margin from revenue and cost, the sum of two credit facilities). A deterministic computation over filed XBRL facts fixed the cases it could reach and was designed to step aside otherwise; yet every round of testing found paths where it produced false contradictions: two independent code reviews (a segment matched to the wrong XBRL member; stated declines compared as positive numbers; full-year growth compared with a single quarter) and the Q&A benchmark (guidance compared with actual results; an annual total compared with a derived quarter). Each is now a regression test. Overriding an LLM is only safe if the override is conservative.

**"Ungrounded" dominates real calls.** Most claims on the Tesla call concern operational metrics that 10-Qs do not report (paid self-driving subscribers, robotaxi miles, order backlog). The correct verdict for those is "ungrounded: not verifiable from filings", which is not the same as false. A practical tool should say so explicitly, as the dashboard does.

**Q&A failures were safe, and the audit caught planted errors.** The generator declined all four trap questions, never cited excerpts it had not been given, and, when retrieval missed the relevant statement line, declined rather than guessed. That made answer accuracy coverage-limited (half the answerable questions were declined): retrieving the right table row for a free-form question is the bottleneck, and it was not tuned on this benchmark because it is the only Q&A test set. The audit raised no false flags on correct answers after the fix and flagged every planted wrong figure, mostly through the arithmetic check. Two checker bugs found by the first benchmark run (guidance compared with actual results; an annual total compared with a derived fourth quarter) had produced false "contradicted" flags on two correct answers; both were fixed with company-neutral rules and regression tests, and the pre-fix numbers are reported alongside.

# 8. Limitations

- **Labels:** the 45 development labels come from two independent LLM annotators (agreement {{IAA_AGREE}}, kappa {{IAA_KAPPA}}), not from a human. All claim-verification metrics are agreement with LLM labels.
- **Small samples and dev-set optimism:** 45 claims, 12 retrieval claims, 16 Q&A questions. Confidence intervals are wide, and the XBRL rules were designed on the development call.
- **No held-out test call:** the NVIDIA Q2 FY2027 test was prepared (frozen prompts, per-company Whisper vocabulary) but not run.
- **Transcript bias:** the Tesla transcript was produced with an earlier Whisper prompt that contained example figures, which may have nudged number transcription; later calls use a vocabulary-only prompt.
- **No speaker diarisation:** analyst questions are filtered by the LLM's reading of the wording, not by speaker identity.
- **Coverage of the arithmetic check:** only metrics in its catalogue, with conservative segment matching; non-GAAP and "excluding" claims, absolute changes ("increased $5 billion") and per-share derivations are not checked even when computable (Tesla's automotive margin excluding credits is computable and was labelled grounded, but the checker refuses it by design).
- **Q&A scoring:** answer correctness is matched automatically on figures (with a listed wrong-period distractor where one lies within tolerance); the questions were written by the developer from the filings.
- **Free-tier models:** Gemini Flash-Lite as main judge; rate limits and transient errors were handled by caching, retries and ERROR records rather than guessing.
- **Parsing:** 91% of table rows carry full period labels; some Microsoft section headers and column labels are imperfect.
- **Copyright:** about 45 short verbatim sentences from the call are stored with the claims for research purposes; the full transcript and audio are not redistributed.

# 9. Future work

Run the frozen pipeline on the NVIDIA test call and label it blind; add human validation of the development labels; add speaker diarisation; extend the XBRL catalogue (per-share and non-GAAP reconciliations where filings define them); improve question-to-table retrieval for Q&A (for example query rewriting into statement-style queries, validated on a separate development question set); add the planned MiniCheck checker for a judge-versus-NLI disagreement analysis; and add more companies and quarters.

# 10. Conclusion

GroundedFin shows that earnings-call claims can be traced to SEC filing evidence automatically, with every verdict accompanied by the evidence, the judge's reasoning and, for computable figures, a deterministic calculation. On the development call the combined system beat the majority baseline and corrected errors that all three LLM judges shared. In Q&A mode the generator declined rather than invented answers when evidence was missing ({{QA_TRAPS}} traps declined, {{QA_ACC}} answerable questions answered correctly), and the audit flagged {{QA_PERTURB}} planted wrong figures with {{QA_FALSEFLAG}} false flags on correct answers. The main open steps are human validation of the labels and a held-out test call.

# Declaration of AI assistance

AI tools were used in developing this project, including for writing code, drafting documentation and producing the evaluation labels described in Section 5. Design decisions and the final content are the author's responsibility.

# References

Asai et al. (2023) Self-RAG, arXiv:2310.11511 · Dhuliawala et al. (2023) Chain-of-Verification, arXiv:2309.11495 · Es et al. (2023) RAGAS, arXiv:2309.15217 · Guan et al. (2026) FinVerify, arXiv:2611.20423 · Guo et al. (2026) FinGround, arXiv:2604.23588 · Hall et al. (2026) VeriFin, arXiv:2608.10213 · Islam et al. (2023) FinanceBench, arXiv:2311.11944 · Jimeno Yepes et al. (2024) Financial Report Chunking for Effective RAG, arXiv:2402.05131 · Karpukhin et al. (2020) Dense Passage Retrieval, arXiv:2004.04906 · Lewis et al. (2020) Retrieval-Augmented Generation, arXiv:2005.11401 · Liu et al. (2023) G-Eval, arXiv:2303.16634 · Liu et al. (2023) Lost in the Middle, arXiv:2307.03172 · Min et al. (2023) FActScore, arXiv:2305.14251 · Panickssery et al. (2024) LLM Evaluators Recognize and Favor Their Own Generations, arXiv:2404.13076 · Radford et al. (2022) Whisper, arXiv:2212.04356 · Reimers and Gurevych (2019) Sentence-BERT, arXiv:1908.10084 · Tang et al. (2024) MiniCheck, arXiv:2404.10774 · Thakur et al. (2024) Judging the Judges, arXiv:2406.12624 · Thorne et al. (2018) FEVER, arXiv:1803.05355 · Xiao et al. (2023) C-Pack (BGE), arXiv:2309.07597 · Zheng et al. (2023) Judging LLM-as-a-Judge, arXiv:2306.05685. Full list of 42: `docs/LITERATURE_REVIEW.md`.

# Appendix A: Reproducing the results

Setup and commands are in `README.md`. `python eval/make_report_assets.py` recomputes every number in Section 6 from the result files and regenerates the figures and this report; `python eval/test_numeric_check.py` runs the checker tests; the dashboard runs with `streamlit run app/streamlit_app.py`.
