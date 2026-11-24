"""
claims.py - earnings-call transcript -> self-contained, checkable claims.

Method (owner decision, 21 Nov 2026: "filter + LLM rewrite", FActScore-style):
  1. Split Whisper segments into sentences, keeping timestamps.
  2. Rule filter: keep sentences with a number or a financial term
     (a cheap, transparent recall-oriented filter).
  3. LLM rewrite (Gemini free tier, temperature 0, strict JSON): for each kept
     sentence, using the previous sentences as context, decide whether it is a
     checkable factual claim about the company, and rewrite it so it stands on
     its own ("it rose to 12.4%" -> "<Company>'s <segment> operating margin
     rose to 12.4% in Q2 2027"). Questions from analysts and
     forward-looking statements are flagged.
  The ORIGINAL sentence and timestamps are always kept, so every rewritten
  claim can be audited against what was actually said.

PROMPT FREEZE (24 Nov 2026, after independent review): example values in the
prompt are generic, not taken from the Tesla development call. The Tesla dev
claims were extracted with an earlier prompt version and are kept frozen (the
labels refer to them). Do not edit this prompt after running the NVIDIA test call.

Known limitation: Whisper has no speaker labels, so analyst vs executive is
the LLM's guess from wording ("is_question"), not diarisation.

Usage: python src/claims.py data/transcripts/<file>.json --ticker TSLA --fy 2026 --fp Q3
"""

import argparse
import hashlib
import json
import os
import re

from judge import CACHE_DIR, DEFAULT_MODEL, _call_api, _parse_json

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT_DIR = os.path.join(ROOT, "data", "claims")
BATCH = 12        # candidate sentences per LLM call
CONTEXT_SENTS = 3  # sentences shown as context before AND after each batch

NUM_WORDS = r"(percent|billion|million|thousand|gigawatt|GWh|basis points|\d)"
FIN_TERMS = (r"(revenue|margin|profit|income|loss|cash|capex|capital expenditure|debt|"
             r"deliver|production|guidance|growth|grew|increase|decrease|decline|record|"
             r"year[- ]over[- ]year|sequential|quarter|EPS|earnings|cost|expense|tariff|"
             r"credits|deployment|backlog|demand)")
CANDIDATE_RE = re.compile(rf"\b{NUM_WORDS}|{FIN_TERMS}", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")

CLAIM_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "idx": {"type": "integer"},
                    "is_question": {"type": "boolean"},
                    "checkable": {"type": "boolean"},
                    "forward_looking": {"type": "boolean"},
                    "claims": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["idx", "is_question", "checkable", "forward_looking", "claims"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

SYSTEM = """You prepare earnings-call sentences for fact-checking against the company's SEC filings.
Company: {company} ({ticker}). Call: {fp} fiscal {fy}.

For each numbered TARGET sentence (use the CONTEXT only to resolve references):
- is_question: true if it is a question or is spoken by an analyst rather than by the company \
(e.g. "I think last quarter you alluded to...", "Can you talk about..."): analysts' words are not company claims.
- forward_looking: true if it is guidance, a plan, expectation or prediction.
- checkable: true only if it states a past or current FACT about the company that a 10-Q/10-K could \
confirm or refute (financial figures, changes, operational metrics, events). Opinions, vision \
statements, pleasantries and questions are not checkable.
- claims: if checkable, rewrite it as 1-3 atomic, SELF-CONTAINED claims: name the company, the metric, \
the period (e.g. "Q2 2027", "sequentially from Q1 2027"), and the comparison basis. Keep every number \
exactly as spoken (do not round, correct or add numbers). PRESERVE every comparison word and qualifier \
from the sentence or its context: "sequentially" / "from Q1" / "year over year", "record", "highest ever", \
"third largest", "excluding one-time items", "GAAP" / "non-GAAP". Dropping one changes what the claim says. Write \
numbers as digits ("12.4%", "$3.2 billion", "45 units"). If not checkable, return an empty list.
Return one item per target sentence, with its idx."""


def sentences(transcript):
    """Whisper segments break mid-sentence, so join them into one stream,
    split into sentences there, and map each sentence back to the start of
    its first segment and the end of its last segment."""
    stream, spans = "", []  # spans: (char_start, char_end, seg)
    for seg in transcript["segments"]:
        t = seg["text"].strip()
        if not t:
            continue
        if stream:
            stream += " "
        spans.append((len(stream), len(stream) + len(t), seg))
        stream += t
    out, pos = [], 0
    for s in SENT_SPLIT.split(stream):
        a = stream.index(s, pos)
        b = a + len(s)
        pos = b
        covering = [seg for (x, y, seg) in spans if x < b and y > a]
        out.append({"start": covering[0]["start"], "end": covering[-1]["end"], "text": s.strip()})
    return out


def normalise_numbers(s):
    """'16.3 percent' -> '16.3%' (medium.en mixes both styles)."""
    return re.sub(r"(\d)\s*percent\b", r"\1%", s, flags=re.I)


def extract(transcript, ticker, company, fy, fp, model=DEFAULT_MODEL):
    sents = sentences(transcript)
    for s in sents:
        s["text"] = normalise_numbers(s["text"])
    cand = [i for i, s in enumerate(sents) if CANDIDATE_RE.search(s["text"]) and len(s["text"].split()) >= 5]
    print(f"{len(sents)} sentences, {len(cand)} pass the rule filter")

    system = SYSTEM.format(company=company, ticker=ticker, fy=fy, fp=fp)
    results = []
    os.makedirs(os.path.join(CACHE_DIR, "..", "claims"), exist_ok=True)
    for b in range(0, len(cand), BATCH):
        batch = cand[b:b + BATCH]
        lo = max(0, batch[0] - CONTEXT_SENTS)
        before = " ".join(s["text"] for s in sents[lo:batch[0]])
        # Context AFTER matters too: "Energy margins improved from 20.4% to 33.1%."
        # is followed by "The sequential margin improvement...", which tells us
        # the comparison basis. Show the full span plus a few sentences after.
        span = " ".join(f"[{j}] {sents[j]['text']}" for j in range(batch[0], min(len(sents), batch[-1] + CONTEXT_SENTS + 1)))
        targets = "\n".join(f"[{i}] {sents[i]['text']}" for i in batch)
        user = (f"CONTEXT before:\n{before}\n\nFULL SPEECH around the targets (numbered):\n{span}"
                f"\n\nTARGET sentences (return one item for each):\n{targets}")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        key = hashlib.sha256(json.dumps([model, messages]).encode()).hexdigest()
        cpath = os.path.join(CACHE_DIR, "..", "claims", key + ".json")
        if os.path.exists(cpath):
            parsed = json.load(open(cpath, encoding="utf-8"))
        else:
            raw = _call_api(model, messages, schema=CLAIM_SCHEMA, schema_name="claims", max_tokens=4000)
            parsed = _parse_json(raw["choices"][0]["message"]["content"])
            json.dump(parsed, open(cpath, "w", encoding="utf-8"))
        by_idx = {it["idx"]: it for it in parsed["items"]}
        for i in batch:
            it = by_idx.get(i)
            if not it:
                continue
            for k, c in enumerate(it["claims"] if it["checkable"] and not it["is_question"] else []):
                results.append({"claim_id": f"{i}.{k}", "sentence_idx": i,
                                "start": sents[i]["start"], "end": sents[i]["end"],
                                "sentence": sents[i]["text"], "claim": c,
                                "forward_looking": it["forward_looking"]})
        print(f"  batch {b // BATCH + 1}/{(len(cand) + BATCH - 1) // BATCH}: {len(results)} claims so far")
    return sents, results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript")
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--company", default=None)
    ap.add_argument("--fy", required=True)
    ap.add_argument("--fp", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    tr = json.load(open(a.transcript, encoding="utf-8"))
    sents, claims = extract(tr, a.ticker, a.company or a.ticker, a.fy, a.fp, a.model)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, os.path.basename(a.transcript))
    json.dump({"transcript": os.path.basename(a.transcript), "ticker": a.ticker,
               "fiscal_year": a.fy, "fiscal_period": a.fp, "model": a.model,
               "n_sentences": len(sents), "claims": claims},
              open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(claims)} claims ({sum(c['forward_looking'] for c in claims)} forward-looking) -> {out}")
