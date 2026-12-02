# Project Form Answers (as drafted in chat)

> I can only vouch for what we drafted together. If your submitted form differs, the form is the source of truth.

## Primary Domain / Industry Category
- Finance, Legal & Compliance
- Secondary overlap (if allowed): Explainable AI, Safety & DeepFake Detection

## Proposed Project Title
**GroundedFin: A Faithfulness-Audited RAG System for Financial Filings Question Answering**

Shorter alternative: ~~*FinGround: Hallucination-Aware RAG for SEC Filing QA*~~ **Do not use:** an arXiv paper titled "FinGround" already exists (2604.23588, Apr 2026). See docs/LITERATURE_REVIEW.md.

Title used on the Project Card PDF (expanded scope):
*GroundedFin: Faithfulness-Audited RAG for Earnings-Call Claim Verification Against SEC Filings*

**Final decision (2 Dec 2026):** the final report uses the submitted form title, "GroundedFin: A Faithfulness-Audited RAG System for Financial Filings Question Answering". The project is solo.

## 7. Project Abstract & Problem Statement
Large language models are increasingly used to answer questions over financial documents such as SEC filings and earnings reports, but they frequently generate claims that sound plausible while being unsupported by the source text. In a compliance-sensitive domain, an ungrounded number or misattributed statement can mislead analysts or violate disclosure standards. This project builds a Retrieval-Augmented Generation (RAG) system that answers natural-language questions over a corpus of public SEC filings and earnings reports, and adds an automated faithfulness-auditing layer. Every generated claim is checked for entailment against its retrieved source chunk, scored for groundedness, and flagged if unsupported. The system outputs both an answer and a transparency report showing which claims are verified and which are hallucinated, turning manual AI-output auditing into a reusable, automated evaluation framework for financial QA.

## Primary GenAI Models & Architecture
- [x] Pre-trained Transformers / LLMs (generation + judge)
- [x] LangChain / LlamaIndex / Agentic Workflows (RAG orchestration, no multi-agent)
- [x] Vector Databases & RAG (ChromaDB)
- [ ] Multimodal Models (Whisper): **only if the form was filled after the earnings-call scope was added.** Tick it if so; it is in the current plan.

## Expected Project Deliverables
- [x] Working Code Repository (GitHub)
- [x] Deployed Web Application / API: Streamlit interface
- [x] Comprehensive Project Report & Benchmarking Results
- [ ] Research Paper Draft (Track A only)
- [ ] Patent / Copyright Application Documentation (Track A only)

## Scope drift to be aware of
The form abstract describes filings QA. The Project Card adds earnings-call audio claim verification. Make sure your submitted title and abstract match what you say in the review.
