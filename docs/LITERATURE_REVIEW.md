# Literature Review: GroundedFin

Compiled 21 Nov 2026. Every paper below was checked against arXiv (ID, title, first author, year). For the 2025–2026 papers, only the **abstracts** were read. Read the full text before quoting any number from them.

Structure: the review follows the pipeline (ingest → chunk → retrieve → judge → evaluate → audio). Each section ends with **"What this means for GroundedFin"**.

---

## 1. Where this project sits

GroundedFin combines three established research lines:

| Line | Question it answers | Anchor papers |
|---|---|---|
| Retrieval-augmented generation (RAG) | How to give an LLM the right source text | Lewis 2020, Karpukhin 2020 |
| Fact verification / factual consistency | Does the source *support* this claim? | FEVER 2018, TRUE 2022, SummaC 2021, AlignScore 2023, MiniCheck 2024 |
| Financial NLP benchmarks | Can models reason over filings and numbers? | FinQA 2021, TAT-QA 2021, FinanceBench 2023 |

Our task is **claim verification** (FEVER-style: claim + evidence → label). The evidence comes from **retrieval** (RAG), and the domain is **financial filings**, which are numeric and table-heavy. The earnings-call angle (spoken claims from executives) is the least-studied part. Section 7 shows that recent work covers claims in filings and LLM answers, but we found nothing that verifies call transcripts against filings. That gap is your project's angle.

---

## 2. RAG foundations

- **Lewis et al. 2020, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"** (arXiv 2005.11401). Coined *RAG*: retrieve passages, then generate conditioned on them. Cite it as the origin of the architecture.
- **Karpukhin et al. 2020, "Dense Passage Retrieval" (DPR)** (2004.04906). Showed dense (embedding) retrieval beating BM25 on open-domain QA. This is why we move beyond TF-IDF.
- **Reimers & Gurevych 2019, "Sentence-BERT"** (1908.10084). The basis of the `sentence-transformers` library we use for embeddings.
- **Xiao et al. 2023, "C-Pack"** (2309.07597). Introduced the BGE embedding models, a strong free choice (e.g. `bge-small-en-v1.5`) that's small enough for a laptop.
- **Liu et al. 2023, "Lost in the Middle"** (2307.03172). LLMs use information at the start and end of long contexts better than the middle. So don't send the judge 20 chunks; send a few well-ranked ones.
- **Gao et al. 2022, "HyDE"** (2212.10496). Retrieval by first writing a hypothetical answer, then embedding that. Possible fix if short claims retrieve poorly.
- **Asai et al. 2023, "Self-RAG"** (2310.11511). The model critiques its own retrieval and generation. Background only; too heavy for a 1-week build.

**What this means for GroundedFin**
1. Your TF-IDF baseline missed "zero debt" ↔ "no outstanding long-term debt". This is a vocabulary mismatch, which dense embeddings handle and TF-IDF can't. That's the motivation DPR gives.
2. Numbers and exact terms ("10-Q", "Q3 2025") are where dense retrieval is *weak* and lexical retrieval is strong. The standard answer is **hybrid retrieval** (BM25 + embeddings, merged with reciprocal rank fusion). Your own baseline result is evidence for this design choice.
3. Keep top-k small (3–5) for the judge, because of Lost in the Middle.

---

## 3. Chunking financial documents

- **Jimeno Yepes et al. 2024, "Financial Report Chunking for Effective Retrieval Augmented Generation"** (2402.05131). This is the most directly relevant chunking paper. It chunks SEC reports by **document element** (title, paragraph, table) instead of fixed token windows, and evaluates on FinanceBench. Element-based chunking improved retrieval and QA over fixed-size chunks.
- **Zhu et al. 2021, "TAT-QA"** (2105.07624) and **Chen et al. 2021, "FinQA"** (2109.00122). Both show that answering financial questions usually needs **a table plus the surrounding text** together, often with arithmetic.

**What this means for GroundedFin**
- Chunk by filing structure: Item (e.g. Item 7 MD&A), heading, paragraph, and **keep each table whole** as its own chunk, with its caption/heading attached.
- Attach metadata to every chunk: `ticker, form, filing_date, fiscal_period, item/section, chunk_type (text|table)`. Then a claim about "Q3" can be filtered to the right filing *before* similarity search. This is your main defence against temporal errors.

---

## 4. Financial QA benchmarks (what "hard" looks like)

- **Islam et al. 2023, "FinanceBench"** (2311.11944). 10,000+ QA pairs over public filings. Its headline finding was that retrieval-augmented LLMs answered a large share of questions incorrectly or refused. It shows that retrieval over 10-Ks is the hard part, not just generation. It also has an open sample you could reuse for extra test claims.
- **Chen et al. 2022, "ConvFinQA"** (2210.03849). Multi-step numerical reasoning in a conversation.
- **Mukherjee et al. 2022, "ECTSum"** (2210.12467). A dataset of **earnings-call transcripts** with summaries. A possible source of real call text, so you can avoid transcribing audio for every call (check its license).
- **Rangapur et al. 2023, "Fin-Fact"** (2309.08793). A financial fact-checking dataset with claims, labels, and explanations. The closest older dataset to your claim → verdict format.

---

## 5. Grounding / faithfulness checkers (the core of the project)

### 5a. NLI-based checkers (small models, no API)
- **Thorne et al. 2018, "FEVER"** (1803.05355). Defined the SUPPORTED / REFUTED / NOT ENOUGH INFO labels. Your `grounded / contradicted / ungrounded` labels map directly to these, so say that in your report. `partial` is your extension.
- **Laban et al. 2021, "SummaC"** (2111.09525). NLI works poorly when the "premise" is a whole document. Split the evidence into sentences and aggregate the scores. This matters for your DeBERTa stretch goal.
- **He et al. 2020, "DeBERTa"** (2006.03654). The backbone of the MNLI model in your stretch goal.
- **Honovich et al. 2022, "TRUE"** (2204.04991). A meta-benchmark showing NLI-based checkers are strong, cheap baselines for factual consistency.
- **Zha et al. 2023, "AlignScore"** (2305.16739). A unified alignment model that beats plain NLI on consistency benchmarks.
- **Tang et al. 2024, "MiniCheck"** (2404.10774). A small fact-checker built for "is this claim supported by this grounding document?". It roughly matches GPT-4-level accuracy at a fraction of the cost. **It fits the stretch goal better than raw DeBERTa-MNLI**, because it was trained for exactly this task.
- **Sharma et al. 2025, "FISCAL"** (2511.19671). Synthetic financial claim-document data used to train MiniCheck-FISCAL, a small verifier for **numerical financial claims**. Directly relevant.

### 5b. LLM-as-judge
- **Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"** (2306.05685). Established LLM-as-judge. Strong judges agree with humans at roughly human–human levels. It also documents **position bias, verbosity bias, and self-enhancement bias**.
- **Liu et al. 2023, "G-Eval"** (2303.16634). Judge with step-by-step evaluation criteria plus a form-filling output. Basis for your reasoning-then-verdict JSON.
- **Panickssery et al. 2024, "LLM Evaluators Recognize and Favor Their Own Generations"** (2404.13076). Self-preference bias. **Cite it to justify** your card's rule: in Q&A mode, the judge must come from a different model family than the answer generator.
- **Thakur et al. 2024, "Judging the Judges"** (2406.12624). Judges can show high percent agreement but low Cohen's κ. They're also sensitive to prompt wording. **Report κ, not just % agreement.**
- **Kim et al. 2024, "Prometheus 2"** (2405.01535). An open evaluator LM. Your card rejected it for local hardware, which is still valid. You could call it hosted, but it isn't a priority.
- **Ravi et al. 2024, "Lynx"** (2407.08488). An open hallucination-detection model. Its HaluBench includes FinanceBench-derived items, a possible extra test set.

### 5c. Claim decomposition
- **Min et al. 2023, "FActScore"** (2305.14251). Break long text into **atomic facts**, then verify each. This is exactly what your Q&A mode needs: answer → atomic claims → verify each → report.
- **Dhuliawala et al. 2023, "Chain-of-Verification"** (2309.11495). The model drafts, plans verification questions, answers them, then revises.
- **Manakul et al. 2023, "SelfCheckGPT"** (2303.08896). Hallucination detection *without* sources, via sampling consistency. Cite it as the contrast: we *have* sources, so evidence-based checking is stronger.

### 5d. Hallucination surveys
- **Huang et al. 2023, "A Survey on Hallucination in LLMs"** (2311.05232). Taxonomy (factuality vs faithfulness hallucination). Use it for your introduction and terminology. Your project is about **faithfulness** (to the source), not world-knowledge factuality.

---

## 6. Evaluating RAG systems

- **Es et al. 2023, "RAGAS"** (2309.15217). Reference-free RAG metrics: faithfulness, answer relevance, context relevance. Its *faithfulness* metric is essentially "claim decomposition plus an LLM checking each claim", so it's a direct conceptual baseline for your audit layer.
- **Saad-Falcon et al. 2023, "ARES"** (2311.09476). Trains lightweight judges and uses a **small human-labeled set plus prediction-powered inference** to give confidence intervals. It's the formal version of your "validate the judge on 100+ hand labels" plan.
- **Niu et al. 2023, "RAGTruth"** (2401.00396). A word-level hallucination corpus for RAG outputs, with a labeling scheme you can borrow for your annotation guidelines.

**What this means for GroundedFin (evaluation design)**
Evaluate the two stages **separately**. Otherwise you can't tell a retrieval miss from a judge error:
1. **Retrieval:** Recall@k / MRR. Was the gold evidence chunk in the top-k?
2. **Judge, given gold evidence:** accuracy, macro-F1, Cohen's κ against your labels, plus a confusion matrix.
3. **End-to-end:** judge given *retrieved* evidence. Compare with step 2 to measure the cost of retrieval errors.
4. Break every number down by claim type (numeric / temporal / qualitative).

---

## 7. Closest recent work (2025–2026): read these, and position against them

| Paper | What it does | How GroundedFin differs / what to borrow |
|---|---|---|
| **Guo et al. 2026, "FinGround: Detecting and Grounding Financial Hallucinations via Atomic Claim Verification"** (2604.23588) | Verify-then-ground pipeline: finance-aware hybrid text+table retrieval → atomic claims typed by a financial taxonomy → verification incl. arithmetic re-checks | **Name clash: do not use "FinGround" as your alternative title.** Very close to your Q&A mode, so cite it and differentiate on the earnings-call input. |
| **Hall et al. 2026, "VeriFin"** (2608.10213) | Neurosymbolic: numeric claims checked against filed **XBRL facts** with a symbolic solver; notes LLM verifiers can accept wrong numbers | Supports adding a **deterministic numeric check** (see decision D1 below) |
| **Guan et al. 2026, "FinVerify"** (2611.20423) | LLM structures claims + evidence; deterministic validators check them. Error taxonomy: **temporal integrity, source fidelity, comparability, accounting integrity, financial-model fidelity** | Borrow the taxonomy for your `partial` / failure analysis |
| **Kumar et al. 2026, "FinReflectKG–HalluBench"** (2603.20252) | 755 groundedness-labeled examples over 10-Ks, compares 6 detector types | Model for your labeled-set design and reporting |
| **Chen et al. 2026, "Beyond Binary Detection"** (2611.02258) | Type-aware hallucination detection on PHANTOM (SEC filings) | Supports per-claim-type reporting instead of one score |
| **Li et al. 2026, numerical hallucination in fine-tuned financial LMs** (2609.04806) | Taxonomy of how detectable numeric hallucinations are | Background for the "numeric claims are hardest" risk |
| **Gyawali et al. 2025, stance detection on SEC filings + earnings-call transcripts** (2510.23464) | Sentence-level corpus from 10-Ks **and** call transcripts (debt, EPS, sales) | Evidence that pairing filings with call transcripts is an accepted research setup |

**Your differentiator, stated honestly:** existing work verifies *LLM-generated answers* against filings. GroundedFin verifies **what executives say on earnings calls** against what they **filed**, using the same machinery, plus the Q&A audit mode. Keep this sentence in your abstract and review talk.

---

## 8. Speech (only after the text pipeline works)

- **Radford et al. 2022, "Whisper"** (2212.04356). Robust large-scale weakly-supervised ASR. Known risk for us: ASR errors on **numbers** ("fifteen" vs "fifty", "$1.2B" formats) would show up as false "ungrounded" verdicts. Evaluate on the transcript *text* first, then measure how much ASR degrades the verdicts.

---

## 9. Design decisions this review raises (owner to decide)

- **D1. Deterministic numeric check via SEC XBRL "companyfacts".** SEC publishes every filed financial figure as structured data, with concept, value, unit, and fiscal period (`data.sec.gov/api/xbrl/companyfacts/CIK##########.json`). A numeric claim like "revenue grew 12%" could be checked by arithmetic instead of trusting the LLM. VeriFin and FinVerify (2026) both argue for this. *Tradeoff:* it directly attacks your main risk and is a strong differentiator, but it adds about 1 day of work.
- **D2. Hybrid retrieval (BM25 + embeddings)** versus embeddings only. Your own baseline result argues for hybrid.
- **D3. Stretch grounding model:** MiniCheck (built for this task) or DeBERTa-MNLI (as written in the card).
- **D4. Earnings-call source:** Whisper on audio from an investor-relations site, or existing transcript text (e.g. ECTSum, or the company's own posted transcript).

---

## 10. Reading list, prioritised for a 1-week review

**Must read (abstract + method + results tables), ~1 hour each**
1. Lewis 2020: RAG
2. FinanceBench 2023
3. Jimeno Yepes 2024: financial report chunking
4. Zheng 2023: LLM-as-a-judge (sections on biases)
5. FActScore 2023
6. RAGAS 2023
7. FinGround 2026 (closest competitor; know how you differ)

**Skim (abstract + figures), ~20 min each**
FEVER, MiniCheck, Panickssery 2024 (self-preference), Thakur 2024 (judges, κ), VeriFin 2026, FinVerify 2026, Lost in the Middle, TAT-QA.

**Cite only (know the one-line contribution)**
DPR, Sentence-BERT, C-Pack/BGE, DeBERTa, SummaC, AlignScore, TRUE, G-Eval, Prometheus 2, Lynx, ARES, RAGTruth, SelfCheckGPT, CoVe, Self-RAG, HyDE, ConvFinQA, FinQA, ECTSum, Fin-Fact, FISCAL, HalluBench, Huang survey, Whisper.

---

## References (arXiv IDs, verified)

| ID | Short cite | Title |
|---|---|---|
| 1803.05355 | Thorne et al. 2018 | FEVER: a large-scale dataset for Fact Extraction and VERification |
| 1908.10084 | Reimers & Gurevych 2019 | Sentence-BERT |
| 2004.04906 | Karpukhin et al. 2020 | Dense Passage Retrieval for Open-Domain QA |
| 2005.11401 | Lewis et al. 2020 | Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks |
| 2006.03654 | He et al. 2020 | DeBERTa |
| 2105.07624 | Zhu et al. 2021 | TAT-QA |
| 2109.00122 | Chen et al. 2021 | FinQA |
| 2111.09525 | Laban et al. 2021 | SummaC |
| 2204.04991 | Honovich et al. 2022 | TRUE: Re-evaluating Factual Consistency Evaluation |
| 2210.03849 | Chen et al. 2022 | ConvFinQA |
| 2210.12467 | Mukherjee et al. 2022 | ECTSum |
| 2212.04356 | Radford et al. 2022 | Whisper |
| 2212.10496 | Gao et al. 2022 | HyDE |
| 2303.08896 | Manakul et al. 2023 | SelfCheckGPT |
| 2303.16634 | Liu et al. 2023 | G-Eval |
| 2305.14251 | Min et al. 2023 | FActScore |
| 2305.16739 | Zha et al. 2023 | AlignScore |
| 2306.05685 | Zheng et al. 2023 | Judging LLM-as-a-Judge |
| 2307.03172 | Liu et al. 2023 | Lost in the Middle |
| 2309.07597 | Xiao et al. 2023 | C-Pack (BGE embeddings) |
| 2309.08793 | Rangapur et al. 2023 | Fin-Fact |
| 2309.11495 | Dhuliawala et al. 2023 | Chain-of-Verification |
| 2309.15217 | Es et al. 2023 | RAGAS |
| 2310.11511 | Asai et al. 2023 | Self-RAG |
| 2311.05232 | Huang et al. 2023 | A Survey on Hallucination in LLMs |
| 2311.09476 | Saad-Falcon et al. 2023 | ARES |
| 2311.11944 | Islam et al. 2023 | FinanceBench |
| 2401.00396 | Niu et al. 2023 | RAGTruth |
| 2402.05131 | Jimeno Yepes et al. 2024 | Financial Report Chunking for Effective RAG |
| 2404.10774 | Tang et al. 2024 | MiniCheck |
| 2404.13076 | Panickssery et al. 2024 | LLM Evaluators Recognize and Favor Their Own Generations |
| 2405.01535 | Kim et al. 2024 | Prometheus 2 |
| 2406.12624 | Thakur et al. 2024 | Judging the Judges |
| 2407.08488 | Ravi et al. 2024 | Lynx |
| 2510.23464 | Gyawali et al. 2025 | Stance Detection on SEC Filings and Earnings Call Transcripts |
| 2511.19671 | Sharma et al. 2025 | FISCAL |
| 2603.20252 | Kumar et al. 2026 | FinReflectKG–HalluBench |
| 2604.23588 | Guo et al. 2026 | FinGround |
| 2608.10213 | Hall et al. 2026 | VeriFin |
| 2609.04806 | Li et al. 2026 | Numerical hallucination in domain-adapted financial LMs |
| 2611.02258 | Chen et al. 2026 | Beyond Binary Detection (PHANTOM) |
| 2611.20423 | Guan et al. 2026 | FinVerify |

Links: `https://arxiv.org/abs/<ID>`
