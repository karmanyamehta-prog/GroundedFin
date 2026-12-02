"""
judge.py - LLM-as-judge: is a claim supported by the retrieved filing evidence?

Input : a claim (str) + a list of evidence chunks (dicts with "id" and "text",
        plus any metadata such as ticker / form / fiscal_period / section).
Output: a dict following the verdict schema below.

WHY THESE DESIGN CHOICES (see docs/LITERATURE_REVIEW.md):
- Labels mirror FEVER (Thorne et al. 2018): grounded ~ SUPPORTED,
  contradicted ~ REFUTED, ungrounded ~ NOT ENOUGH INFO. "partial" is our
  extension for claims where part matches and part does not (e.g. right
  number, wrong period).
- "reasoning" comes BEFORE "verdict" in the schema, so the model compares
  first and labels second (G-Eval, Liu et al. 2023).
- temperature 0 + strict JSON schema: as reproducible and parseable as an
  API allows. Note: temperature 0 is NOT a guarantee of identical outputs.
- The judge must quote evidence verbatim; we check the quote really exists
  in the evidence. A missing quote is a red flag for a judge hallucination.
- Results are cached on disk (key = model + prompt), so re-running the
  evaluation costs nothing.
- The model is a HYPOTHESIS. Validate it against hand labels (eval/) and
  compare at least one alternative judge before trusting it.

Providers: Google AI Studio (Gemini, free tier) or OpenRouter; both via the
OpenAI-compatible chat-completions format. Prefix a model with "gemini/" for Gemini.
Keys are read from GEMINI_API_KEY / OPENROUTER_API_KEY (.env locally).
"""

import hashlib
import json
import os
import re
import sys
import time

import requests
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

# Two providers, both speaking the OpenAI chat-completions format.
# A model name starting with "gemini/" goes to Google AI Studio (free tier);
# anything else goes to OpenRouter.
PROVIDERS = {
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "key_env": "GEMINI_API_KEY",
        "min_interval_s": float(os.environ.get("GEMINI_MIN_INTERVAL_S", "6")),  # free-tier pacing
    },
    "openrouter": {
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "key_env": "OPENROUTER_API_KEY",
        "min_interval_s": 0.0,
    },
}
DEFAULT_MODEL = os.environ.get("JUDGE_MODEL", "gemini/gemini-3.5-flash-lite")
_last_call = {}


def _provider(model):
    if model.startswith("gemini/"):
        return "gemini", model.split("/", 1)[1]
    return "openrouter", model
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", ".cache", "judge")

VERDICTS = ["grounded", "partial", "ungrounded", "contradicted"]
CLAIM_TYPES = ["numeric", "temporal", "qualitative"]

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "claim_type": {"type": "string", "enum": CLAIM_TYPES},
        "reasoning": {"type": "string"},
        "evidence_id": {"type": ["string", "null"]},
        "evidence_quote": {"type": "string"},
        "verdict": {"type": "string", "enum": VERDICTS},
        "score": {"type": "number"},
    },
    "required": ["claim_type", "reasoning", "evidence_id",
                 "evidence_quote", "verdict", "score"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are a meticulous financial-disclosure auditor. You check whether a CLAIM \
(for example, something an executive said on an earnings call) is supported by EVIDENCE \
excerpts from the company's SEC filings. Use ONLY the evidence provided, never outside knowledge.

Verdict definitions:
- grounded: the evidence explicitly supports every part of the claim (numbers, direction of \
change, time period, and subject all match; rounding consistent with the evidence is fine).
- partial: some part is supported but another part is NOT ADDRESSED by the evidence \
(e.g. one of two facts unsupported). This includes claims that are BROADER than the evidence: \
if the claim drops a qualifier the evidence has (claim "zero debt", evidence "no long-term debt"), \
the verdict is partial, because the claim says more than the filing does.
- contradicted: the evidence directly states something incompatible with the claim. This includes \
the right figure attributed to the WRONG period, unit, or comparison basis \
(claim "9% growth in fiscal 2024", evidence "9% growth in fiscal 2025"): the filing states a different fact.
- ungrounded: the evidence neither supports nor contradicts the claim (not enough information).

Rules:
1. Check numbers carefully: value, unit (millions vs billions, % vs percentage points), \
period (quarter vs year, which fiscal year), and comparison basis (YoY vs QoQ). \
If you must compute (e.g. growth rate), show the arithmetic in reasoning.
2. claim_type: numeric if the claim states a quantity; temporal if its core is timing or period \
without a quantity; otherwise qualitative.
3. evidence_quote: copy the single most relevant sentence or table row VERBATIM from the evidence \
(exact characters). Use "" if nothing is relevant. evidence_id: the id of that excerpt, or null.
4. score: your confidence from 0.0 to 1.0 that the claim is fully supported \
(grounded ~1, contradicted ~0).
5. Write reasoning first, then decide the verdict. Respond with JSON only."""


def _format_evidence(chunks):
    parts = []
    for c in chunks:
        meta = {k: v for k, v in c.items() if k not in ("id", "text") and v not in (None, "")}
        meta_str = ", ".join(f"{k}={v}" for k, v in meta.items())
        parts.append(f"[{c['id']}] ({meta_str})\n{c['text']}")
    return "\n\n".join(parts)


def build_messages(claim, chunks):
    user = f"CLAIM:\n{claim}\n\nEVIDENCE:\n{_format_evidence(chunks)}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def _norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def _cache_path(model, messages):
    key = hashlib.sha256(json.dumps([model, messages], sort_keys=True).encode()).hexdigest()
    return os.path.join(CACHE_DIR, f"{key}.json")


def _call_api(model, messages, max_retries=5, schema=None, schema_name="verdict", max_tokens=1200, plain=False):
    provider, model_id = _provider(model)
    cfg = PROVIDERS[provider]
    api_key = os.environ.get(cfg["key_env"])
    if not api_key:
        sys.exit(f"{cfg['key_env']} is not set. Add it to your .env file.")

    # Free tiers limit requests per minute: keep a minimum gap between calls.
    wait = cfg["min_interval_s"] - (time.time() - _last_call.get(provider, 0))
    if wait > 0:
        time.sleep(wait)

    body = {
        "model": model_id,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": True, "schema": schema or VERDICT_SCHEMA},
        },
    }
    # Free-tier gemini-3.5-flash hangs >90 s in strict-schema mode but answers in
    # 30-60 s with plain JSON mode; the verdict is validated after parsing anyway.
    if os.environ.get("JUDGE_JSON_MODE") == "json_object":
        body["response_format"] = {"type": "json_object"}
    if plain:  # free-text generation (Q&A answers)
        body.pop("response_format", None)
    timeout_s = float(os.environ.get("JUDGE_TIMEOUT_S", "90"))
    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(max_retries):
        try:
            resp = requests.post(cfg["url"], headers=headers, json=body, timeout=timeout_s)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
            _last_call[provider] = time.time()
            if attempt < max_retries - 1:
                time.sleep(5)
                continue
            raise
        _last_call[provider] = time.time()
        if resp.status_code in (429, 500, 502, 503) and attempt < max_retries - 1:
            time.sleep(min(60, 5 * 2 ** attempt))  # back off: 5, 10, 20, 40 s
            continue
        if not resp.ok:
            raise RuntimeError(f"{provider} HTTP {resp.status_code}: {resp.text[:400]}")
        return resp.json()
    raise RuntimeError("unreachable")


def _parse_json(text):
    text = text.strip()
    # Some models wrap JSON in ```json fences despite instructions.
    m = re.search(r"\{.*\}", text, flags=re.S)
    return json.loads(m.group(0) if m else text)


def judge(claim, chunks, model=DEFAULT_MODEL, use_cache=True):
    """Return the verdict dict, plus bookkeeping fields:
    model, quote_found (bool), cached (bool), usage (tokens, if available)."""
    messages = build_messages(claim, chunks)
    path = _cache_path(model, messages)

    if use_cache and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            out = json.load(f)
        out["cached"] = True
        return out

    # Reasoning models sometimes spend the whole token budget "thinking" and
    # return empty content. Retry once; then fail loudly rather than guess.
    for attempt in range(2):
        raw = _call_api(model, messages, max_tokens=int(os.environ.get("JUDGE_MAX_TOKENS", "4000")))
        choice = raw["choices"][0]
        content = choice["message"].get("content")
        if content and content.strip():
            break
    else:
        raise RuntimeError(
            f"Judge {model} returned empty content twice "
            f"(finish_reason={choice.get('finish_reason')!r})."
        )
    out = _parse_json(content)

    # Schema sanity (strict mode is not honoured by every model).
    if out.get("verdict") not in VERDICTS:
        raise ValueError(f"Bad verdict from judge: {out.get('verdict')!r}")
    out["score"] = max(0.0, min(1.0, float(out.get("score", 0.0))))

    # Did the judge quote text that really exists in the evidence?
    quote = out.get("evidence_quote") or ""
    all_text = _norm(" ".join(c["text"] for c in chunks))
    out["quote_found"] = (quote == "") or (_norm(quote) in all_text)

    out["model"] = model
    out["usage"] = raw.get("usage", {})
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    out["cached"] = False
    return out


if __name__ == "__main__":
    # Smoke test on the SYNTHETIC 'Example Corp' text from retrieval_demo.py
    # (fictional, not SEC data). Evidence is hand-picked here, so this tests
    # the judge only, not retrieval.
    ev = [
        {"id": "c0", "section": "Item 7", "fiscal_period": "FY2025",
         "text": "Total net revenue for fiscal 2025 was 4.20 billion dollars, an increase of 9 percent compared to fiscal 2024."},
        {"id": "c2", "section": "Item 7", "fiscal_period": "FY2025",
         "text": "Gross margin was 41 percent in fiscal 2025 compared to 43 percent in fiscal 2024, reflecting higher component and logistics costs."},
        {"id": "c4", "section": "Item 7", "fiscal_period": "FY2025",
         "text": "As of the end of fiscal 2025 the company held 890 million dollars in cash and cash equivalents and had no outstanding long-term debt."},
    ]
    tests = [
        ("Revenue grew 9 percent this year.", "grounded"),
        ("We ended the year with zero debt.", "partial"),          # Rule A
        ("Gross margin expanded to 45 percent.", "contradicted"),
        ("We opened three new offices in Asia.", "ungrounded"),
        ("Revenue grew 9 percent to 4.2 billion in fiscal 2024.", "contradicted"),  # Rule B
    ]
    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    print(f"judge model: {model}\n")
    for claim, expected in tests:
        r = judge(claim, ev, model=model)
        flag = "OK " if r["verdict"] == expected else "XX "
        print(f"{flag}{claim}")
        print(f"    expected={expected}  got={r['verdict']}  score={r['score']:.2f}  "
              f"type={r['claim_type']}  quote_found={r['quote_found']}  cached={r['cached']}")
        print(f"    reasoning: {r['reasoning'][:220]}")
        print()
