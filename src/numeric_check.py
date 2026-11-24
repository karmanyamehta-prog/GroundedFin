"""
numeric_check.py - D1: deterministic arithmetic check of numeric claims
against XBRL facts (data/xbrl/facts.jsonl, from src/xbrl_facts.py).

Two steps, with a strict division of labour:
  1. LLM (Gemini, temperature 0, strict JSON) turns the claim into a SPEC:
     metric, segment, comparison basis, claimed value(s), unit, qualifier.
     The LLM never does arithmetic and never sees any filing numbers.
  2. Plain Python finds the facts for the right period / segment, COMPUTES
     the metric, and compares with the claim within the precision it was
     stated with. Output: match | mismatch | not_checkable, plus a trace.

Owner decision (24 Nov 2026): when the result is match/mismatch it OVERRIDES
the LLM judge (match -> grounded, mismatch -> contradicted); the judge's
verdict stays visible. not_checkable -> the judge decides.

Safety rule: adjustments the filing does not define ("excluding credits",
"non-GAAP", "adjusted") make a claim not_checkable, never a mismatch.

Why (literature review section 7): VeriFin (2608.10213) and FinVerify
(2611.20423) show LLM verifiers accept wrong numbers; deterministic
validators over filed XBRL facts do not.
"""

import hashlib
import json
import os
import re
from datetime import date
from functools import lru_cache

from judge import CACHE_DIR, DEFAULT_MODEL, _call_api, _parse_json

ROOT = os.path.join(os.path.dirname(__file__), "..")
FACTS = os.path.join(ROOT, "data", "xbrl", "facts.jsonl")

# metric -> how to compute it. "concepts": first concept found wins.
BASE = {
    "revenue": ["us-gaap:Revenues", "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"],
    "cost_of_revenue": ["us-gaap:CostOfRevenue", "us-gaap:CostOfGoodsAndServicesSold"],
    "gross_profit": ["us-gaap:GrossProfit"],
    "operating_income": ["us-gaap:OperatingIncomeLoss"],
    "operating_expenses": ["us-gaap:OperatingExpenses"],
    "net_income": ["us-gaap:NetIncomeLoss"],
    "research_and_development": ["us-gaap:ResearchAndDevelopmentExpense",
                                 "us-gaap:ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    "sga": ["us-gaap:SellingGeneralAndAdministrativeExpense"],
    "capex": ["us-gaap:PaymentsToAcquirePropertyPlantAndEquipment", "us-gaap:PaymentsToAcquireProductiveAssets"],
    "operating_cash_flow": ["us-gaap:NetCashProvidedByUsedInOperatingActivities"],
    "cash": ["us-gaap:CashAndCashEquivalentsAtCarryingValue"],
    "short_term_investments": ["us-gaap:ShortTermInvestments", "us-gaap:AvailableForSaleSecuritiesDebtSecuritiesCurrent",
                               "us-gaap:MarketableSecuritiesCurrent"],
    "eps_diluted": ["us-gaap:EarningsPerShareDiluted"],
}
INSTANT = {"cash", "short_term_investments"}          # balance-sheet (point in time)
METRICS = ["revenue", "cost_of_revenue", "gross_profit", "gross_margin", "operating_income",
           "operating_margin", "operating_expenses", "net_income", "research_and_development", "sga",
           "capex", "operating_cash_flow", "free_cash_flow", "cash_and_investments", "eps_diluted", "other"]

SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "has_number": {"type": "boolean"},
        "number_is_metric_value": {"type": "boolean"},
        "metric": {"type": "string", "enum": METRICS},
        "segment": {"type": "string"},
        "adjustments": {"type": "string"},
        "basis_explicit": {"type": "boolean"},
        "basis": {"type": "string", "enum": ["level", "from_to_sequential", "from_to_yoy",
                                             "change_pct_sequential", "change_pct_yoy"]},
        "period": {"type": "string", "enum": ["current_quarter", "previous_quarter",
                                              "same_quarter_last_year", "year_to_date"]},
        "value": {"type": ["number", "null"]},
        "from_value": {"type": ["number", "null"]},
        "value_text": {"type": "string"},
        "unit": {"type": "string", "enum": ["percent", "usd", "usd_thousands", "usd_millions",
                                            "usd_billions", "usd_per_share", "other"]},
        "qualifier": {"type": "string", "enum": ["exact", "approximately", "more_than", "less_than"]},
    },
    "required": ["has_number", "number_is_metric_value", "metric", "segment", "adjustments", "basis_explicit", "basis", "period", "value",
                 "from_value", "value_text", "unit", "qualifier"],
    "additionalProperties": False,
}

SPEC_PROMPT = """Convert a financial claim into a structured spec. Do NOT compute anything and do NOT \
add numbers that are not in the claim. Company: {ticker}. The call is about {fp} fiscal {fy} ("this quarter").

Fields:
- has_number: does the claim state a specific quantity?
- number_is_metric_value: true ONLY if the claimed number is the value (or change) of the metric itself. \
False if the number belongs to an item that contributed to or affected the metric (e.g. "net income was \
impacted by a $290M Bitcoin gain": 290 is the gain, not net income; "margins improved due to $500M of \
tariff refunds": 500 is the refunds, not the margin).
- metric: the closest metric from the enum; "other" if none fits (e.g. deliveries, GWh, miles, subscribers, debt facilities).
  gross_margin / operating_margin are percentages of revenue. free_cash_flow = operating cash flow minus capex.
  cash_and_investments = cash + short-term investments.
- segment: business segment or product line if the claim is about one (e.g. "energy generation and storage", \
"services and other", "automotive"), else "".
- adjustments: any exclusion or non-GAAP adjustment in the claim ("excluding regulatory credits", "non-GAAP", \
"adjusted"), else "".
- basis: level = a single value; from_to_* = "from X to Y" (X earlier, Y current); change_pct_* = growth rate. \
"sequentially"/"quarter over quarter" -> *_sequential; "year over year"/"versus last year" -> *_yoy.
- basis_explicit: true only if the claim itself says which comparison (sequential / year over year / versus a \
named period); false if it just says "from X to Y" or "grew N%" without saying versus when.
- period: which period the main value refers to (usually current_quarter).
- value: the main claimed number as written (18.1 for "18.1%", 28 for "28 billion", 787 for "787 million"). \
from_value: X in "from X to Y", else null. value_text: the exact number text from the claim.
- unit: unit of value. qualifier: approximately ("about", "roughly", "~"), more_than ("over", "more than", \
"above"), less_than ("under", "below", "nearly", "almost"), else exact."""


# ------------------------------------------------------------ facts and periods
@lru_cache(maxsize=1)
def _facts():
    with open(FACTS, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def _d(s):
    return date.fromisoformat(s)


def _days(f):
    return (_d(f["end"]) - _d(f["start"])).days if f.get("start") else 0


def _filing_end(ticker, fy, fp):
    """Period end (as a date string) of the filing for (ticker, fy, fp)."""
    ends = [f["end"] or f["instant"] for f in _facts()
            if f["ticker"] == ticker and f["fiscal_year"] == str(fy) and f["fiscal_period"] == fp
            and f["concept"] in BASE["revenue"] and not f["dims"]]
    return max(ends) if ends else None


def _shift(end, days):
    return _d(end).toordinal() - days


def quarter_window(ticker, end_date):
    """(start, end) of the ~3-month period ending on end_date, from the facts."""
    for f in _facts():
        if f["ticker"] == ticker and f["end"] == end_date and 80 <= _days(f) <= 100:
            return f["start"], f["end"]
    return None


def previous_quarter_end(ticker, end_date):
    """End date of the quarter before the one ending end_date (any fact with a ~3-month period)."""
    target = _d(end_date).toordinal() - 91
    cands = {f["end"] for f in _facts() if f["ticker"] == ticker and f.get("start") and 80 <= _days(f) <= 100}
    best = min(cands, key=lambda e: abs(_d(e).toordinal() - target), default=None)
    return best if best and abs(_d(best).toordinal() - target) <= 10 else None


def year_ago_end(ticker, end_date):
    target = _d(end_date).toordinal() - 364
    cands = {f["end"] or f["instant"] for f in _facts() if f["ticker"] == ticker}
    best = min(cands, key=lambda e: abs(_d(e).toordinal() - target), default=None)
    return best if best and abs(_d(best).toordinal() - target) <= 10 else None


# ------------------------------------------------------------ segment matching
def _tokens(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s.split(":")[-1].replace("Member", ""))
    return {t for t in re.findall(r"[a-z]+", s.lower()) if t not in {"and", "the", "of", "segment", "total"}}


def _segment_ok(fact, segment):
    if not segment:
        return not fact["dims"]
    if len(fact["dims"]) != 1:
        return False
    want = _tokens(segment)
    have = _tokens(fact["dims"][0][1])
    return bool(want) and want <= have | {"business"} and len(have - want) <= 1


# ------------------------------------------------------------ value lookup
def base_value(ticker, metric, end, segment, trace, ytd=False):
    """Value of a BASE metric for the quarter (or YTD) ending `end`."""
    concepts = BASE[metric]
    pool = [f for f in _facts() if f["ticker"] == ticker and f["concept"] in concepts and _segment_ok(f, segment)]
    if metric in INSTANT:
        hits = [f for f in pool if f["instant"] == end]
    elif ytd:
        hits = sorted([f for f in pool if f["end"] == end], key=_days, reverse=True)[:1]
    else:
        hits = [f for f in pool if f["end"] == end and 80 <= _days(f) <= 100]
    for c in concepts:  # concept priority
        h = [f for f in hits if f["concept"] == c]
        if h:
            f = h[0]
            trace.append(f"{metric}{'[' + segment + ']' if segment else ''} {f.get('start') or ''}..{end}: "
                         f"{f['value']:,.0f} ({c.split(':')[1]}, {f['source_file']})")
            return f["value"]
    if metric not in INSTANT and not ytd:
        # 10-Qs report cash flows year-to-date only: quarter = YTD(this) - YTD(previous quarter)
        prev = previous_quarter_end(ticker, end)
        cur_ytd = [f for f in pool if f["end"] == end and _days(f) > 100]
        if prev and cur_ytd:
            cur = max(cur_ytd, key=_days)
            prev_ytd = [f for f in pool if f["end"] == prev and f["start"] == cur["start"]]
            if prev_ytd:
                v = cur["value"] - prev_ytd[0]["value"]
                trace.append(f"{metric} quarter to {end} = YTD {cur['value']:,.0f} - YTD to {prev} "
                             f"{prev_ytd[0]['value']:,.0f} = {v:,.0f}")
                return v
            if _days(cur) <= 100 + 92:  # first YTD = 6 months, previous quarter is Q1 (3 months)
                q1 = [f for f in pool if f["end"] == prev and f["start"] == cur["start"] and 80 <= _days(f) <= 100]
                if q1:
                    v = cur["value"] - q1[0]["value"]
                    trace.append(f"{metric} quarter to {end} = H1 {cur['value']:,.0f} - Q1 {q1[0]['value']:,.0f} = {v:,.0f}")
                    return v
    trace.append(f"{metric}{'[' + segment + ']' if segment else ''} for period ending {end}: no fact found")
    return None


def metric_value(ticker, metric, end, segment, trace, ytd=False):
    g = lambda m: base_value(ticker, m, end, segment, trace, ytd)  # noqa: E731
    if metric in BASE:
        return g(metric)
    if metric == "gross_margin":
        rev = g("revenue")
        gp = g("gross_profit") if not segment else None
        if gp is None and rev is not None:
            cost = g("cost_of_revenue")
            gp = rev - cost if cost is not None else None
        if rev and gp is not None:
            v = 100 * gp / rev
            trace.append(f"gross margin = {gp:,.0f} / {rev:,.0f} = {v:.2f}%")
            return v
        return None
    if metric == "operating_margin":
        oi, rev = g("operating_income"), g("revenue")
        if oi is not None and rev:
            v = 100 * oi / rev
            trace.append(f"operating margin = {oi:,.0f} / {rev:,.0f} = {v:.2f}%")
            return v
        return None
    if metric == "free_cash_flow":
        ocf, capex = g("operating_cash_flow"), g("capex")
        if ocf is not None and capex is not None:
            v = ocf - capex
            trace.append(f"free cash flow = {ocf:,.0f} - {capex:,.0f} = {v:,.0f}")
            return v
        return None
    if metric == "cash_and_investments":
        c, s = g("cash"), g("short_term_investments")
        if c is not None and s is not None:
            trace.append(f"cash + short-term investments = {c + s:,.0f}")
            return c + s
        return None
    return None


# ------------------------------------------------------------ comparison
SCALE = {"usd": 1, "usd_thousands": 1e3, "usd_millions": 1e6, "usd_billions": 1e9, "percent": 1, "usd_per_share": 1}


def _tolerance(value_text, unit_scale):
    """Half a unit of the last stated digit: '18.1' -> 0.05, '28' -> 0.5 (in claim units)."""
    m = re.search(r"\d+(?:\.(\d+))?", value_text.replace(",", ""))
    dec = len(m.group(1)) if m and m.group(1) else 0
    return 0.5 * 10 ** (-dec) * unit_scale


def compare(claimed, computed, spec, unit_scale):
    tol = _tolerance(spec["value_text"] or str(claimed), unit_scale)
    q = spec["qualifier"]
    if q == "approximately":
        tol = max(tol, 0.03 * abs(claimed))
    if q == "more_than":
        return computed >= claimed - tol, f"computed {computed:,.4g} >= claimed {claimed:,.4g}?"
    if q == "less_than":
        return computed <= claimed + tol and computed >= 0.9 * claimed, \
            f"computed {computed:,.4g} <= claimed {claimed:,.4g} (and within 10%)?"
    return abs(computed - claimed) <= tol, f"|{computed:,.6g} - {claimed:,.6g}| <= {tol:,.4g}?"


# ------------------------------------------------------------ spec + check
def claim_spec(claim, ticker, fy, fp, model=DEFAULT_MODEL):
    msgs = [{"role": "system", "content": SPEC_PROMPT.format(ticker=ticker, fy=fy, fp=fp)},
            {"role": "user", "content": f"CLAIM: {claim}"}]
    key = hashlib.sha256(json.dumps([model, msgs]).encode()).hexdigest()
    path = os.path.join(CACHE_DIR, "..", "specs", key + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    raw = _call_api(model, msgs, schema=SPEC_SCHEMA, schema_name="spec", max_tokens=2000)
    spec = _parse_json(raw["choices"][0]["message"]["content"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(spec, open(path, "w"))
    return spec


def check(claim, ticker, fy, fp, model=DEFAULT_MODEL):
    return _check_with_spec(claim, ticker, fy, fp, claim_spec(claim, ticker, fy, fp, model))


def _check_with_spec(claim, ticker, fy, fp, spec):
    res = {"status": "not_checkable", "spec": spec, "trace": [], "computed": None, "reason": ""}
    tr = res["trace"]
    if not spec["has_number"] or spec["value"] is None:
        res["reason"] = "no specific number in the claim"
        return res
    if not spec.get("number_is_metric_value", True):
        res["reason"] = "the number describes a component/driver of the metric, not the metric itself"
        return res
    if spec["metric"] == "other":
        res["reason"] = "metric not in the XBRL catalogue (e.g. deliveries, GWh, subscribers)"
        return res
    if spec["adjustments"].strip():
        res["reason"] = f"claim uses an adjustment the filing does not define: '{spec['adjustments']}'"
        return res
    if spec["unit"] == "other":
        res["reason"] = "unit not supported"
        return res

    end = _filing_end(ticker, fy, fp)
    if not end:
        res["reason"] = f"no filing for {ticker} {fp} FY{fy}"
        return res
    ends = {"current_quarter": end, "previous_quarter": previous_quarter_end(ticker, end),
            "same_quarter_last_year": year_ago_end(ticker, end), "year_to_date": end}
    basis, seg = spec["basis"], spec["segment"].strip()
    is_pct_metric = spec["metric"] in ("gross_margin", "operating_margin")
    unit_scale = SCALE[spec["unit"]]

    def val(e, ytd=False):
        return metric_value(ticker, spec["metric"], e, seg, tr, ytd) if e else None

    cur_end = ends[spec["period"]]
    cur = val(cur_end, ytd=spec["period"] == "year_to_date")
    if cur is None:
        res["reason"] = "required facts not found for that period/segment"
        return res

    # Comparison basis not stated in the claim: test both, accept whichever the
    # filed numbers support, and say which in the trace.
    if basis != "level" and not spec.get("basis_explicit", True):
        results = []
        for b in ("sequential", "yoy"):
            alt = {**spec, "basis": basis.rsplit("_", 1)[0] + "_" + b, "basis_explicit": True}
            sub = _check_with_spec(claim, ticker, fy, fp, alt)
            results.append((b, sub))
            if sub["status"] == "match":
                sub["trace"].insert(0, f"basis not stated in claim; numbers match a {b} comparison")
                sub["spec"] = spec
                return sub
        b, sub = results[0] if results[0][1]["status"] == "mismatch" else results[1]
        if all(r["status"] == "mismatch" for _, r in results):
            sub["trace"].insert(0, "basis not stated; numbers match neither a sequential nor a yoy comparison")
        sub["spec"] = spec
        return sub

    checks = []
    if basis.startswith("change_pct"):
        prev_end = ends["previous_quarter"] if basis.endswith("sequential") else ends["same_quarter_last_year"]
        prev = val(prev_end)
        if prev is None or prev == 0:
            res["reason"] = "comparison-period facts not found"
            return res
        growth = (cur - prev) / abs(prev) * 100 if not is_pct_metric else cur - prev
        tr.append(f"change = {'(cur - prev) / prev' if not is_pct_metric else 'cur - prev (points)'} = {growth:.2f}%")
        res["computed"] = growth
        checks.append(compare(spec["value"], growth, spec, 1))
    else:
        cur_c = cur if is_pct_metric or spec["unit"] in ("percent", "usd_per_share") else cur / unit_scale
        res["computed"] = cur_c
        checks.append(compare(spec["value"], cur_c, spec, 1))
        if basis.startswith("from_to") and spec["from_value"] is not None:
            prev_end = ends["previous_quarter"] if basis.endswith("sequential") else ends["same_quarter_last_year"]
            prev = val(prev_end)
            if prev is None:
                res["reason"] = "earlier-period facts not found"
                return res
            prev_c = prev if is_pct_metric or spec["unit"] in ("percent", "usd_per_share") else prev / unit_scale
            checks.append(compare(spec["from_value"], prev_c, {**spec, "value_text": str(spec["from_value"])}, 1))
    for ok, why in checks:
        tr.append(("MATCH  " if ok else "DIFFER ") + why)
    res["status"] = "match" if all(ok for ok, _ in checks) else "mismatch"
    return res


if __name__ == "__main__":
    import sys
    c = " ".join(sys.argv[1:]) or "Tesla's energy gross margins improved sequentially from 20.4% to 33.1% in Q3 2026."
    r = check(c, "TSLA", "2026", "Q3")
    print(json.dumps(r["spec"], indent=1))
    print("\n".join(r["trace"]))
    print("=>", r["status"], r["reason"])
