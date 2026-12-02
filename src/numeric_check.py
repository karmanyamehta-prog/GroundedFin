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

Safety rule: when in doubt -> not_checkable, never mismatch. Applies to:
adjustments the filing does not define (non-GAAP, "excluding ..."), numbers
that describe a component/driver, a unit that does not fit the metric, a
segment that does not resolve to exactly one XBRL member, an unstated
comparison basis that cannot be computed both ways, and company-specific
metric definitions (free cash flow outside FCF_TICKERS).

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
                                              "same_quarter_last_year", "year_to_date", "fiscal_year"]},
        "forward_looking": {"type": "boolean"},
        "value": {"type": ["number", "null"]},
        "from_value": {"type": ["number", "null"]},
        "value_text": {"type": "string"},
        "from_value_text": {"type": "string"},
        "unit": {"type": "string", "enum": ["percent", "usd", "usd_thousands", "usd_millions",
                                            "usd_billions", "usd_per_share", "other"]},
        "qualifier": {"type": "string", "enum": ["exact", "approximately", "more_than", "less_than", "nearly"]},
        "direction": {"type": "string", "enum": ["up", "down", "flat", "none"]},
        "unverifiable_qualifiers": {"type": "string"},
    },
    "required": ["has_number", "number_is_metric_value", "metric", "segment", "adjustments", "basis_explicit", "basis", "period", "forward_looking", "value",
                 "from_value", "value_text", "from_value_text", "unit", "qualifier",
                 "direction", "unverifiable_qualifiers"],
    "additionalProperties": False,
}

SPEC_PROMPT = """Convert a financial claim into a structured spec. Do NOT compute anything and do NOT \
add numbers that are not in the claim. Company: {ticker}. The call is about {fp} fiscal {fy} ("this quarter").

Fields:
- has_number: does the claim state a specific quantity?
- number_is_metric_value: true ONLY if the claimed number is the value (or change) of the metric itself. \
False if the number belongs to an item that contributed to or affected the metric (e.g. "net income \
included a $40M gain on an asset sale": 40 is the gain, not net income; "margins improved due to a $75M \
insurance recovery": 75 is the recovery, not the margin).
- metric: the closest metric from the enum; "other" if none fits (e.g. deliveries, GWh, miles, subscribers, debt facilities).
  gross_margin / operating_margin are percentages of revenue. free_cash_flow = operating cash flow minus capex.
  cash_and_investments = cash + short-term investments.
- segment: the business segment or product line, in the company's words, if the claim is about one \
(e.g. "cloud", "data center", "wearables"), else "".
- adjustments: any exclusion or non-GAAP adjustment in the claim ("excluding one-time items", "non-GAAP", \
"adjusted", "constant currency"), else "".
- basis: level = a single value; from_to_* = "from X to Y" (X earlier, Y current); change_pct_* = growth rate. \
"sequentially"/"quarter over quarter" -> *_sequential; "year over year"/"versus last year" -> *_yoy.
- basis_explicit: true only if the claim itself says which comparison (sequential / year over year / versus a \
named period); false if it just says "from X to Y" or "grew N%" without saying versus when.
- period: which period the main value refers to: current_quarter ("this quarter", the call's quarter), \
previous_quarter, same_quarter_last_year, year_to_date, or fiscal_year (a full fiscal/calendar year, e.g. \
"for fiscal year 2026", "full-year").
- forward_looking: true if the claim is a forecast, guidance, plan or expectation ("expects", "will", \
"guidance", "outlook", "plans to"), even if it names an amount; false for reported results.
- value: the main claimed number as written (12.5 for "12.5%", 7 for "7 billion", 640 for "640 million"). \
value_text: the exact text of that number. from_value: X in "from X to Y", else null; from_value_text: its \
exact text ("" if none).
- direction: the direction of change the claim asserts ("increased", "grew", "rose" -> up; "decreased", \
"declined", "fell" -> down; "flat", "unchanged", "stable" -> flat), else none. Fill it even if there is no number.
- unverifiable_qualifiers: any extra assertion beyond the number/direction that the company's own figures for \
these periods cannot confirm, e.g. "record", "all-time high", "highest in years", "third best", "first time", \
"industry-leading"; else "".
- unit: unit of value. qualifier: approximately ("about", "roughly", "~"), more_than ("over", "more than", \
"above"), less_than ("under", "below", "less than"), nearly ("nearly", "almost", "just under"), else exact."""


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
# Review finding (24 Nov): token-SUBSET matching let "automotive" match Sales,
# Leasing, Revenues and Segment members at once, and revenue/cost could come
# from different members (a true 18.5% margin was computed as 34.15%).
# Now: a segment resolves to exactly ONE member by EXACT token set, and every
# fact in a computation uses that same member; anything else -> not_checkable.
# ALIASES: documented exceptions where the filing itself names the line.
ALIASES = {
    # Tesla 10-Q: "Gross margin for total automotive" = total automotive revenues
    # (sales + regulatory credits + leasing), not the wider Automotive segment.
    ("TSLA", "automotive"): "tsla:AutomotiveRevenuesMember",
}
STOP = {"and", "the", "of", "total"}


def _tokens(s):
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s.split(":")[-1].replace("Member", ""))
    raw = re.findall(r"[a-z]+", s.lower())
    merged, i = [], 0
    while i < len(raw):  # "IPhone" splits into i + phone: join single letters to the next word
        if len(raw[i]) == 1 and i + 1 < len(raw):
            merged.append(raw[i] + raw[i + 1])
            i += 2
        else:
            merged.append(raw[i])
            i += 1
    # crude singular form so "services" equals ServiceMember
    return {t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
            for t in merged if t not in STOP}


def resolve_member(ticker, segment):
    """Return (member, explanation). member None = not resolvable."""
    key = (ticker, " ".join(sorted(_tokens(segment))))
    for (t, seg), m in ALIASES.items():
        if t == ticker and " ".join(sorted(_tokens(seg))) == key[1]:
            return m, f"segment '{segment}' -> {m.split(':')[1]} (documented alias)"
    want = _tokens(segment)
    members = {f["dims"][0][1] for f in _facts()
               if f["ticker"] == ticker and len(f["dims"]) == 1 and f["concept"] in BASE["revenue"]}
    exact = sorted(m for m in members if _tokens(m) == want)
    if len(exact) == 1:
        return exact[0], f"segment '{segment}' -> {exact[0].split(':')[1]}"
    if len(exact) > 1:
        return None, f"segment '{segment}' is ambiguous: {[m.split(':')[1] for m in exact]}"
    # No exact match: accept the UNIQUE most general member containing all the
    # words ("energy" -> EnergyGenerationAndStorage, not ...Sales/...Leasing/
    # ...Segment). A tie (e.g. "automotive": Sales/Leasing/Revenues/Segment all
    # one word longer) is ambiguous -> not checkable. Company-neutral rule.
    sup = [m for m in members if want and want <= _tokens(m)]
    if sup:
        fewest = min(len(_tokens(m) - want) for m in sup)
        best = sorted(m for m in sup if len(_tokens(m) - want) == fewest)
        if len(best) == 1:
            return best[0], (f"segment '{segment}' -> {best[0].split(':')[1]} "
                             f"(closest member containing all words; {len(sup)} candidates)")
        return None, f"segment '{segment}' is ambiguous: {[m.split(':')[1] for m in best]}"
    return None, f"segment '{segment}' matches no XBRL member"


def _member_ok(fact, member):
    if member is None:
        return not fact["dims"]
    return len(fact["dims"]) == 1 and fact["dims"][0][1] == member


# ------------------------------------------------------------ value lookup
PER_SHARE = {"eps_diluted"}
YTD_MONTHS = {"Q1": 3, "Q2": 6, "Q3": 9, "FY": 12}


def _fmt(metric, v):
    return f"{v:.4g}" if metric in PER_SHARE else f"{v:,.0f}"


def base_value(ticker, metric, end, member, trace, ytd_months=None):
    """Value of a BASE metric for the quarter (or the YTD of ytd_months) ending `end`."""
    concepts = BASE[metric]
    pool = [f for f in _facts() if f["ticker"] == ticker and f["concept"] in concepts and _member_ok(f, member)]
    label = metric + (f"[{member.split(':')[1]}]" if member else "")
    if metric in INSTANT:
        hits = [f for f in pool if f["instant"] == end]
    elif ytd_months:
        # Review finding: "longest period ending here" picked Amazon's trailing-
        # twelve-month figure. Require the fiscal YTD length (+/- 20 days).
        hits = [f for f in pool if f["end"] == end and f.get("start")
                and abs(_days(f) - ytd_months * 30.44) <= 20]
    else:
        hits = [f for f in pool if f["end"] == end and 80 <= _days(f) <= 100]
    for c in concepts:  # concept priority
        h = [f for f in hits if f["concept"] == c]
        if h:
            f = h[0]
            trace.append(f"{label} {f.get('start') or ''}..{end}: {_fmt(metric, f['value'])} "
                         f"({c.split(':')[1]}, {f['source_file']})")
            return f["value"]
    if metric not in INSTANT and metric not in PER_SHARE and not ytd_months:
        # 10-Qs report cash flows year-to-date only. Quarter = longer period minus
        # a shorter one with the SAME concept and SAME start, exactly one quarter
        # shorter, ending at the previous quarter end. (Per-share values are not
        # additive, so they are never derived.)
        prev = previous_quarter_end(ticker, end)
        if prev:
            for c in concepts:
                curs = [f for f in pool if f["concept"] == c and f["end"] == end and f.get("start") and _days(f) > 100]
                for cur in sorted(curs, key=_days):
                    for pf in pool:
                        if (pf["concept"] == c and pf["end"] == prev and pf.get("start") == cur["start"]
                                and 80 <= _days(cur) - _days(pf) <= 100):
                            v = cur["value"] - pf["value"]
                            trace.append(f"{label} quarter to {end} = {_days(cur)}-day {_fmt(metric, cur['value'])} "
                                         f"- {_days(pf)}-day to {prev} {_fmt(metric, pf['value'])} = {_fmt(metric, v)} "
                                         f"({c.split(':')[1]})")
                            return v
    trace.append(f"{label} for period ending {end}: no fact found")
    return None


FCF_TICKERS = {"TSLA", "MSFT"}  # filings define FCF as operating cash flow - capex; others differ (AMZN: TTM, net of proceeds; NVDA: incl. principal payments)


def metric_value(ticker, metric, end, member, trace, ytd_months=None):
    g = lambda m: base_value(ticker, m, end, member, trace, ytd_months)  # noqa: E731
    if metric in BASE:
        return g(metric)
    if metric == "gross_margin":
        rev = g("revenue")
        gp = g("gross_profit") if not member else None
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


def compare(claimed, computed, value_text, qualifier):
    tol = _tolerance(value_text or f"{claimed:g}", 1)
    if qualifier == "approximately":
        tol = max(tol, 0.03 * abs(claimed))
    if qualifier == "more_than":
        return computed >= claimed - tol, f"computed {computed:,.4g} >= claimed {claimed:,.4g}?"
    if qualifier == "less_than":
        return computed <= claimed + tol, f"computed {computed:,.4g} <= claimed {claimed:,.4g}?"
    if qualifier == "nearly":  # "nearly / almost X": just below X (within 10%)
        return 0.9 * claimed - tol <= computed <= claimed + tol, \
            f"computed {computed:,.4g} within 10% below claimed {claimed:,.4g}?"
    return abs(computed - claimed) <= tol, f"|{computed:,.6g} - {claimed:,.6g}| <= {tol:,.4g}?"


# ------------------------------------------------------------ spec + check
def claim_spec(claim, ticker, fy, fp, model=DEFAULT_MODEL):
    msgs = [{"role": "system", "content": SPEC_PROMPT.format(ticker=ticker, fy=fy, fp=fp)},
            {"role": "user", "content": f"CLAIM: {claim}"}]
    key = hashlib.sha256(json.dumps([model, msgs, SPEC_SCHEMA], sort_keys=True).encode()).hexdigest()
    path = os.path.join(CACHE_DIR, "..", "specs", key + ".json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    raw = _call_api(model, msgs, schema=SPEC_SCHEMA, schema_name="spec", max_tokens=2000)
    spec = _parse_json(raw["choices"][0]["message"]["content"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(spec, open(path, "w", encoding="utf-8"))
    return spec


BASIS_WORDS = re.compile(
    r"sequential|quarter[- ]on[- ]quarter|quarter[- ]over[- ]quarter|\bq/?o/?q\b|year[- ]over[- ]year|"
    r"year[- ]on[- ]year|\by/?o/?y\b|versus|\bvs\.?\b|compared|prior[- ](year|quarter|period)|"
    r"last (year|quarter)|a year (ago|earlier)|previous (year|quarter)|same (quarter|period)|"
    r"from (the )?(first|second|third|fourth) quarter|\bfrom q[1-4]\b|\bover q[1-4]\b", re.I)


YEAR_WORDS = re.compile(r"full[- ]year|fiscal year|for the year|annual|\bfy ?(20)?\d\d\b|\bfiscal (20)?\d\d\b|"
                        r"\b(in|for) (fiscal )?20\d\d\b|twelve months|12 months", re.I)
QUARTER_WORDS = re.compile(r"quarter|\bq[1-4]\b|three months|three-month", re.I)
FORWARD_WORDS = re.compile(r"\b(expects?|expected|expecting|will|guidance|outlook|forecasts?|plans? to|anticipates?|targets?|"
                           r"projects?|projected|intends?|should|on track|aims? to|estimated|going to|next year)\b", re.I)
SEQ_WORDS = re.compile(r"sequential|quarter[- ](on|over)[- ]quarter|\bq/?o/?q\b|last quarter|previous quarter|prior quarter", re.I)
YOY_WORDS = re.compile(r"year[- ](on|over)[- ]year|\by/?o/?y\b|a year (ago|earlier)|last year|prior[- ]year|previous year|"
                       r"same (quarter|period) (of|in|a|last)", re.I)
DOWN_WORDS = re.compile(r"\b(declin\w*|decreas\w*|fell|fall\w*|dropp?\w*|down|lower|reduc\w*|contract\w*|shr[ai]nk\w*)\b", re.I)
UP_WORDS = re.compile(r"\b(increas\w*|grew|grow\w*|rose|rise\w*|up|higher|improv\w*|expand\w*)\b", re.I)
ABS_CHANGE = re.compile(r"\b(increas\w*|decreas\w*|grew|rose|fell|declin\w*|up|down)\s+(by\s+)?(approximately\s+|about\s+|nearly\s+)?\$", re.I)
LOSS_WORDS = re.compile(r"\b(net|operating) loss\b|\bloss of\b", re.I)


def verify_spec(claim, spec, fp=None):
    """Deterministic guards on the LLM spec (they only make the checker MORE cautious):
    - basis said to be stated but no basis words in the claim -> not stated (2 Dec:
      'improved from 20.4% to 33.1%' was read as year-over-year);
    - forward-looking words but the spec says otherwise -> forward-looking;
    - a 10-K scope, year words and no quarter words, but period=current_quarter ->
      fiscal_year (2 Dec: Apple FY net sales was compared with the derived Q4)."""
    guards = []
    if spec.get("basis_explicit") and spec.get("basis", "level") != "level" and not BASIS_WORDS.search(claim):
        spec = {**spec, "basis_explicit": False}
        guards.append("no basis words in claim; basis treated as not stated")
    if not spec.get("forward_looking") and FORWARD_WORDS.search(claim):
        spec = {**spec, "forward_looking": True}
        guards.append("forward-looking wording in claim")
    if fp == "FY" and spec.get("period") == "current_quarter" and YEAR_WORDS.search(claim) and not QUARTER_WORDS.search(claim):
        spec = {**spec, "period": "fiscal_year"}
        guards.append("full-year wording with a 10-K scope; period set to fiscal_year")
    # Final review (2 Dec): declines were compared as positive numbers.
    if spec.get("direction", "none") == "none" and DOWN_WORDS.search(claim) and not UP_WORDS.search(claim):
        spec = {**spec, "direction": "down"}
        guards.append("decline wording in claim; direction set to down")
    numeric = bool(spec.get("has_number")) and spec.get("value") is not None
    # Final review (2 Dec): direction-only claims ignored a stated basis.
    if not numeric and spec.get("direction", "none") != "none":
        if SEQ_WORDS.search(claim) and not YOY_WORDS.search(claim):
            spec = {**spec, "basis": "change_pct_sequential", "basis_explicit": True}
            guards.append("sequential wording; basis set to sequential")
        elif YOY_WORDS.search(claim) and not SEQ_WORDS.search(claim):
            spec = {**spec, "basis": "change_pct_yoy", "basis_explicit": True}
            guards.append("year-over-year wording; basis set to yoy")
    if numeric and spec.get("basis") == "level" and ABS_CHANGE.search(claim):
        spec = {**spec, "unsupported": "absolute change ('increased $X') cannot be expressed in the spec"}
        guards.append("absolute change wording")
    if (numeric and spec.get("basis") == "level" and LOSS_WORDS.search(claim) and spec.get("value", 0) > 0
            and spec.get("metric") in ("net_income", "operating_income")):
        spec = {**spec, "value": -spec["value"]}
        guards.append("loss wording; claimed value made negative")
    if guards:
        spec = {**spec, "basis_guard": "; ".join(guards)}
    return spec


def check(claim, ticker, fy, fp, model=DEFAULT_MODEL):
    spec = verify_spec(claim, claim_spec(claim, ticker, fy, fp, model), fp)
    res = _check_with_spec(claim, ticker, fy, fp, spec)
    if spec.get("basis_guard"):
        res["trace"].insert(0, "spec guard: " + spec["basis_guard"])
    return res


PCT_METRICS = {"gross_margin", "operating_margin"}
USD_UNITS = {"usd", "usd_thousands", "usd_millions", "usd_billions"}


def _unit_fits(spec):
    """Review finding: a dollar metric with a percent unit was compared directly."""
    m, u, b = spec["metric"], spec["unit"], spec["basis"]
    if b.startswith("change_pct"):
        return u == "percent"
    if m in PCT_METRICS:
        return u == "percent"
    if m in PER_SHARE:
        return u == "usd_per_share"
    return u in USD_UNITS


def _check_with_spec(claim, ticker, fy, fp, spec):
    res = {"status": "not_checkable", "spec": spec, "trace": [], "computed": None, "reason": ""}
    tr = res["trace"]

    def stop(reason):
        res["reason"] = reason
        return res

    numeric = bool(spec["has_number"]) and spec["value"] is not None
    # Owner decision (2 Dec 2026): direction-only claims ("operating expenses
    # increased sequentially") are checked by the SIGN of the computed change.
    directional = not numeric and spec.get("direction", "none") in ("up", "down", "flat")
    if not numeric and not directional:
        return stop("no specific number or direction in the claim")
    if spec.get("forward_looking"):
        # Q&A benchmark finding (2 Dec): "expects capex in excess of $20B in 2026"
        # was compared with Q3 ACTUAL capex. Guidance is never checked against actuals.
        return stop("forward-looking statement (guidance cannot be checked against reported figures)")
    if spec.get("unsupported"):
        return stop(spec["unsupported"])
    if numeric and not spec.get("number_is_metric_value", True):
        return stop("the number describes a component/driver of the metric, not the metric itself")
    if spec["metric"] == "other":
        return stop("metric not in the XBRL catalogue (e.g. deliveries, GWh, subscribers)")
    if spec["adjustments"].strip():
        return stop(f"claim uses an adjustment the filing does not define: '{spec['adjustments']}'")
    if numeric and (spec["unit"] == "other" or not _unit_fits(spec)):
        return stop(f"unit '{spec['unit']}' does not fit metric '{spec['metric']}' with basis '{spec['basis']}'")
    if directional and not spec["basis"].startswith("change_pct"):
        # a direction is a change: which comparison, if not stated, is tested both ways below
        spec = {**spec, "basis": "change_pct_" + (spec["basis"].rsplit("_", 1)[-1]
                                                   if spec["basis"].startswith("from_to") else "sequential"),
                "basis_explicit": spec["basis"].startswith("from_to") and spec.get("basis_explicit", False)}
        res["spec"] = spec
    if spec["metric"] == "free_cash_flow" and ticker not in FCF_TICKERS:
        return stop(f"{ticker} defines free cash flow differently from operating cash flow - capex")

    member, approx_member = None, False
    if spec["segment"].strip():
        member, why = resolve_member(ticker, spec["segment"].strip())
        if member is None:
            return stop(why)
        approx_member = "closest member" in why
        tr.append(why)

    end = _filing_end(ticker, fy, fp)
    if not end:
        return stop(f"no filing for {ticker} {fp} FY{fy}")
    basis = spec["basis"]

    # Comparison basis not stated in the claim: try both. Review finding: return
    # mismatch only if BOTH bases could be computed and BOTH differ.
    if basis != "level" and not spec.get("basis_explicit", True):
        subs = {}
        for b in ("sequential", "yoy"):
            alt = {**spec, "basis": basis.rsplit("_", 1)[0] + "_" + b, "basis_explicit": True}
            subs[b] = _check_with_spec(claim, ticker, fy, fp, alt)
            if subs[b]["status"] == "match":
                subs[b]["trace"].insert(0, f"basis not stated in claim; numbers match a {b} comparison")
                subs[b]["spec"] = spec
                return subs[b]
        if all(r["status"] == "mismatch" for r in subs.values()):
            out = subs["sequential"]
            out["trace"].insert(0, "basis not stated; numbers match neither a sequential nor a yoy comparison")
            out["trace"] += ["-- yoy reading --"] + subs["yoy"]["trace"]
            out["spec"] = spec
            return out
        failed = [f"{b}: {r['reason']}" for b, r in subs.items() if r["status"] == "not_checkable"]
        return stop("basis not stated and not both comparisons computable (" + "; ".join(failed) + ")")

    ends = {"current_quarter": end, "previous_quarter": previous_quarter_end(ticker, end),
            "same_quarter_last_year": year_ago_end(ticker, end), "year_to_date": end, "fiscal_year": end}
    if spec["period"] == "fiscal_year" and fp != "FY":
        return stop("full-year claim, but the scope's filing is a quarterly 10-Q")
    multi_period = spec["period"] in ("year_to_date", "fiscal_year")
    if basis.endswith("sequential") and (multi_period or spec["period"] == "previous_quarter"):
        return stop("a sequential comparison is not defined for this period (YTD/full-year, or the previous quarter itself)")
    is_pct = spec["metric"] in PCT_METRICS
    to_claim_units = (lambda v: v) if (is_pct or spec["unit"] in ("percent", "usd_per_share") or directional) \
        else (lambda v: v / SCALE[spec["unit"]])

    def val(e, ytd=False):
        if not e:
            return None
        return metric_value(ticker, spec["metric"], e, member, tr, YTD_MONTHS.get(fp) if ytd else None)

    cur = val(ends[spec["period"]], ytd=spec["period"] in ("year_to_date", "fiscal_year"))
    if cur is None:
        return stop("required facts not found for that period/segment")

    def prev_val():
        # Final review (2 Dec): YTD/full-year figures were compared with a single
        # quarter. The comparison period must have the SAME length (prior-year YTD/FY).
        if multi_period:
            return val(ends["same_quarter_last_year"], ytd=True)
        return val(ends["previous_quarter"] if basis.endswith("sequential") else ends["same_quarter_last_year"])

    # Final review (2 Dec): "declined 56%" arrives as value 56. For a stated decline the
    # computed change must be negative AND its magnitude is compared with the claimed
    # number, so qualifiers keep their meaning ("down more than 70%" = magnitude > 70).
    claimed = spec["value"]
    decline = (numeric and basis.startswith("change_pct") and spec.get("direction") == "down"
               and claimed is not None and claimed > 0)

    def cmp_change(computed):
        if not decline:
            return compare(claimed, computed, spec["value_text"], spec["qualifier"])
        ok, why = compare(claimed, -computed, spec["value_text"], spec["qualifier"])
        return computed < 0 and ok, f"decline: computed {computed:+.2f}% < 0 and magnitude {why}"

    checks = []
    if basis.startswith("change_pct"):
        prev = prev_val()
        if prev is None or prev == 0:
            return stop("comparison-period facts not found")
        if directional:
            rel = (cur - prev) / abs(prev) * 100
            pts = cur - prev
            want = spec["direction"]
            if want == "flat":  # margins: within 0.5 points; amounts: within 2% relative
                ok = abs(pts) <= 0.5 if is_pct else abs(rel) <= 2.0
            else:
                ok = rel > 0 if want == "up" else rel < 0
            tr.append(f"change = (cur - prev) / |prev| = {rel:+.2f}%" + (f" ({pts:+.2f} points)" if is_pct else ""))
            res["computed"] = rel
            checks.append((ok, f"claimed direction '{want}' vs computed {rel:+.2f}%"
                               + ((" (flat = within 0.5 points)" if is_pct else " (flat = within +/-2%)") if want == "flat" else "")))
        elif is_pct:
            # "margin up N%" is ambiguous (points or relative): accept either reading
            pts, rel = cur - prev, (cur - prev) / abs(prev) * 100
            tr.append(f"change = {pts:.2f} points, or {rel:.2f}% relative")
            ok_p, why_p = cmp_change(pts)
            ok_r, why_r = cmp_change(rel)
            res["computed"] = pts
            checks.append((ok_p or ok_r, f"points: {why_p} / relative: {why_r}"))
        else:
            growth = (cur - prev) / abs(prev) * 100
            tr.append(f"change = (cur - prev) / prev = {growth:.2f}%")
            res["computed"] = growth
            checks.append(cmp_change(growth))
    else:
        res["computed"] = to_claim_units(cur)
        checks.append(compare(claimed, res["computed"], spec["value_text"], spec["qualifier"]))
        if basis.startswith("from_to") and spec["from_value"] is not None:
            prev = prev_val()
            if prev is None:
                return stop("earlier-period facts not found")
            checks.append(compare(spec["from_value"], to_claim_units(prev),
                                  spec.get("from_value_text") or f"{spec['from_value']:g}", "exact"))
    for ok, why in checks:
        tr.append(("MATCH  " if ok else "DIFFER ") + why)
    res["status"] = "match" if all(ok for ok, _ in checks) else "mismatch"
    if res["status"] == "mismatch" and approx_member:
        # Final review (2 Dec): "Microsoft 365 Commercial cloud" resolved to a broader
        # parent line and a filed fact was contradicted. Approximate segment matches may
        # confirm, never contradict.
        tr.append("segment matched only approximately: a mismatch is not trusted")
        res["status"] = "not_checkable"
        return stop("segment matched only approximately (closest member); mismatch not trusted")
    # Owner decision (2 Dec 2026): figures match but the claim adds wording the
    # figures cannot confirm ("all-time high") -> partial (Rule A), via combine().
    extra = (spec.get("unverifiable_qualifiers") or "").strip()
    if res["status"] == "match" and extra:
        res["unverified_qualifier"] = extra
        tr.append(f"NOTE   figures match, but '{extra}' cannot be confirmed from the filed figures -> partial")
    return res


if __name__ == "__main__":
    import sys
    c = " ".join(sys.argv[1:]) or "Tesla's energy gross margins improved sequentially from 20.4% to 33.1% in Q3 2026."
    r = check(c, "TSLA", "2026", "Q3")
    print(json.dumps(r["spec"], indent=1))
    print("\n".join(r["trace"]))
    print("=>", r["status"], r["reason"])
