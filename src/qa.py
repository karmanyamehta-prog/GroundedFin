"""
qa.py - Q&A mode with a faithfulness audit (the form abstract's "transparency report").

question -> hybrid retrieval (company + period scope) -> ANSWER by a generator LLM
-> split the answer into atomic, self-contained claims -> AUDIT each claim with the
same pipeline as earnings-call claims (fresh retrieval, LLM judge, XBRL arithmetic
check, override rule) -> transparency report.

Design choices (literature review sections 5-6):
- Generator and auditor come from DIFFERENT model families (Project Card rule;
  Panickssery et al. 2024 self-preference bias): generator = NVIDIA Nemotron
  (OpenRouter free tier), auditor = Gemini Flash-Lite (the main judge).
- Claim decomposition follows FActScore (Min et al. 2023).
- groundedness = (grounded + 0.5 * partial) / number of claims, a RAGAS-style
  faithfulness score (Es et al. 2023). "Ungrounded" is not "false": it means the
  filings in scope do not confirm the claim.
- Each claim is audited against evidence retrieved for THAT claim, not only the
  generator's context, so unsupported additions are caught.

Usage: python src/qa.py "What was NVIDIA's revenue last quarter?" --ticker NVDA --fy 2027 --fp Q2
"""

import argparse
import hashlib
import json
import os
import re

from judge import CACHE_DIR, DEFAULT_MODEL, _call_api, _parse_json, judge
from numeric_check import check as numeric_check
from pipeline import combine
from retrieve import call_scope, evidence_for_judge, retrieve

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT_DIR = os.path.join(ROOT, "data", "qa")
GEN_MODEL = os.environ.get("QA_GEN_MODEL", "nvidia/nemotron-3.5-super-vl:free")

GEN_PROMPT = """You answer questions about a company using ONLY the SEC filing excerpts provided.
Rules: be concise (at most 5 sentences); state figures with their period and units; cite the excerpt id \
in square brackets after each fact, e.g. [c001234]; if the excerpts do not contain the answer, say exactly \
"The provided filings do not state this." Do not use outside knowledge."""

SPLIT_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {"type": "string"}}},
    "required": ["claims"], "additionalProperties": False,
}
SPLIT_PROMPT = """Split the ANSWER into atomic factual claims (one fact each), FActScore-style.
Each claim must stand alone: name the company, the metric, the period and the comparison basis, and keep \
every number exactly as written. Drop citations like [c001234], hedges and statements that the filings do \
not contain something. Company: {company}. Return {{"claims": [...]}}."""


def _cached(kind, payload, fn):
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    path = os.path.join(CACHE_DIR, "..", kind, key + ".json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    out = fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    return out


def generate(question, evidence, model=GEN_MODEL):
    ctx = "\n\n".join(f"[{e['id']}] ({e['ticker']} {e['form']} {e['fiscal_period']}, period ended "
                      f"{e['period_end']})\n{e['text']}" for e in evidence)
    msgs = [{"role": "system", "content": GEN_PROMPT},
            {"role": "user", "content": f"QUESTION: {question}\n\nEXCERPTS:\n{ctx}"}]

    def call():
        for _ in range(2):  # reasoning models sometimes return empty content
            raw = _call_api(model, msgs, plain=True, max_tokens=3000)
            txt = (raw["choices"][0]["message"].get("content") or "").strip()
            if txt:
                return {"answer": txt}
        raise RuntimeError(f"{model} returned an empty answer twice")
    return _cached("qa_gen", [model, msgs], call)["answer"]


def split_claims(answer, company, model=DEFAULT_MODEL):
    if "do not state this" in answer.lower() and len(answer) < 120:
        return []
    msgs = [{"role": "system", "content": SPLIT_PROMPT.format(company=company)},
            {"role": "user", "content": f"ANSWER: {answer}"}]

    def call():
        raw = _call_api(model, msgs, schema=SPLIT_SCHEMA, schema_name="claims", max_tokens=2000)
        return _parse_json(raw["choices"][0]["message"]["content"])
    return [c.strip() for c in _cached("qa_split", [model, msgs], call)["claims"] if c.strip()]


def audit_claim(claim, ticker, fy, fp, scope, audit_model=DEFAULT_MODEL):
    hits = retrieve(claim, ticker=ticker, source_files=scope, k=6)
    ev = evidence_for_judge(hits, max_items=4)
    try:
        jv = judge(claim, ev, model=audit_model)
    except Exception as e:  # record, never invent a verdict
        jv = {"verdict": "ERROR", "score": 0.0, "claim_type": "", "reasoning": f"{type(e).__name__}: {str(e)[:200]}",
              "evidence_quote": "", "evidence_id": None, "quote_found": False, "model": audit_model}
    try:
        nc = numeric_check(claim, ticker, fy, fp)
    except Exception as e:
        nc = {"status": "not_checkable", "reason": f"spec step failed: {type(e).__name__}", "trace": [],
              "spec": None, "computed": None}
    return {"claim": claim, "evidence": ev, "verdict": combine(jv, nc), "judge_verdict": jv, "numeric_check": nc}


def answer_and_audit(question, ticker, company, fy, fp, gen_model=GEN_MODEL, audit_model=DEFAULT_MODEL):
    scope = call_scope(ticker, fy, fp)
    hits = retrieve(question, ticker=ticker, source_files=scope, k=8)
    ctx = evidence_for_judge(hits, max_items=5)
    answer = generate(question, ctx, gen_model)
    claims = split_claims(answer, company, audit_model)
    audited = [audit_claim(c, ticker, fy, fp, scope, audit_model) for c in claims]
    scored = [a["verdict"]["verdict"] for a in audited if a["verdict"]["verdict"] != "ERROR"]
    g = sum(v == "grounded" for v in scored) + 0.5 * sum(v == "partial" for v in scored)
    cited = set(re.findall(r"\[(c\d{6})\]", answer))
    return {
        "question": question, "ticker": ticker, "fiscal_year": fy, "fiscal_period": fp, "scope": scope,
        "generator": gen_model, "auditor": audit_model, "answer": answer, "context": ctx,
        "citations_valid": sorted(cited & {e["id"] for e in ctx}), "citations_invalid": sorted(cited - {e["id"] for e in ctx}),
        "refused": len(claims) == 0,
        "claims": audited,
        "groundedness": round(g / len(scored), 3) if scored else None,
        "flagged": [a["claim"] for a in audited if a["verdict"]["verdict"] in ("ungrounded", "contradicted")],
    }


def print_report(r):
    print(f"Q: {r['question']}\nA ({r['generator']}): {r['answer']}\n")
    if r["citations_invalid"]:
        print(f"  ! cited ids not in the provided excerpts: {r['citations_invalid']}")
    for a in r["claims"]:
        v = a["verdict"]
        by = "XBRL" if v.get("decided_by") == "xbrl" else "judge"
        print(f"  [{v['verdict'].upper():12} by {by:5}] {a['claim']}")
    print(f"\n  groundedness = {r['groundedness']}  |  flagged: {len(r['flagged'])}  |  refused: {r['refused']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--company", default=None)
    ap.add_argument("--fy", required=True)
    ap.add_argument("--fp", required=True)
    a = ap.parse_args()
    r = answer_and_audit(a.question, a.ticker, a.company or a.ticker, a.fy, a.fp)
    print_report(r)
    os.makedirs(OUT_DIR, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", a.question.lower())[:60].strip("_")
    json.dump(r, open(os.path.join(OUT_DIR, f"{a.ticker}_{slug}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
