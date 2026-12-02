"""
test_numeric_check.py - regression tests for src/numeric_check.py (D1).

Part 1 (no API calls): hand-built SPECS go straight into the deterministic
checker. Covers every failure found by the independent review (24 Nov 2026)
and companies other than Tesla. Expected values were derived by hand from
the XBRL facts.
Part 2 (LLM spec step, cached): end-to-end claims. These are Tesla DEV-call
claims, so they show the logic works on known cases; they are not an
accuracy estimate.

Run: python eval/test_numeric_check.py [--no-llm]
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from numeric_check import _check_with_spec, check, verify_spec  # noqa: E402

BASE = {"has_number": True, "number_is_metric_value": True, "segment": "", "adjustments": "",
        "basis_explicit": True, "basis": "level", "period": "current_quarter", "from_value": None,
        "from_value_text": "", "qualifier": "exact", "direction": "none", "unverifiable_qualifiers": "",
        "forward_looking": False}


def spec(metric, value, unit, **kw):
    return {**BASE, "metric": metric, "value": value, "value_text": kw.pop("value_text", "" if value is None else f"{value:g}"),
            "unit": unit, **kw}


# (description, ticker, fy, fp, spec, expected)
SPEC_CASES = [
    # review finding 1: segment matching
    ("TSLA total automotive margin 18.5% (alias)", "TSLA", "2026", "Q3",
     spec("gross_margin", 18.5, "percent", segment="automotive"), "match"),
    ("TSLA automotive margin 34.2% (old bug made this match)", "TSLA", "2026", "Q3",
     spec("gross_margin", 34.2, "percent", segment="automotive"), "mismatch"),
    ("TSLA automotive revenues 20.56B", "TSLA", "2026", "Q3",
     spec("revenue", 20.56, "usd_billions", segment="automotive"), "match"),
    ("TSLA energy margin 33.1% (exact member)", "TSLA", "2026", "Q3",
     spec("gross_margin", 33.1, "percent", segment="energy generation and storage"), "match"),
    ("TSLA 'energy' -> unique closest member EnergyGenerationAndStorage", "TSLA", "2026", "Q3",
     spec("gross_margin", 33.1, "percent", segment="energy"), "match"),
    ("AMZN 'stores' is ambiguous (Online vs Physical) -> not checkable", "AMZN", "2026", "Q3",
     spec("revenue", 1.0, "usd_billions", segment="stores"), "not_checkable"),
    ("MSFT 'cloud' is ambiguous (Intelligent vs Microsoft Cloud) -> not checkable", "MSFT", "2027", "Q1",
     spec("revenue", 1.0, "usd_billions", segment="cloud"), "not_checkable"),
    ("TSLA unknown segment -> not checkable", "TSLA", "2026", "Q3",
     spec("revenue", 1.0, "usd_billions", segment="robotaxi"), "not_checkable"),
    ("NVDA 'other' must not grab OtherCountriesMember", "NVDA", "2027", "Q2",
     spec("revenue", 1.0, "usd_billions", segment="other"), "not_checkable"),
    # review finding 2: unstated basis where only one basis is computable (Q1)
    ("TSLA Q1 revenue -10.1% basis unstated -> not mismatch", "TSLA", "2026", "Q1",
     spec("revenue", -10.1, "percent", basis="change_pct_sequential", basis_explicit=False), "not_checkable"),
    # review finding 3: qualifiers, units, YTD, EPS, FCF
    ("TSLA Q3 capex under $10B (true: 4.73B)", "TSLA", "2026", "Q3",
     spec("capex", 10, "usd_billions", qualifier="less_than"), "match"),
    ("TSLA Q3 capex nearly $5B (true: 4.73B)", "TSLA", "2026", "Q3",
     spec("capex", 5, "usd_billions", qualifier="nearly"), "match"),
    ("TSLA revenue with a percent unit -> not checkable", "TSLA", "2026", "Q3",
     spec("revenue", 16, "percent"), "not_checkable"),
    ("AMZN Q3 YTD operating cash flow = 9-month figure, not TTM", "AMZN", "2026", "Q3",
     spec("operating_cash_flow", None, "usd_billions", period="year_to_date"), "AMZN_YTD"),
    ("AAPL FY quarter EPS is never derived by subtraction", "AAPL", "2026", "FY",
     spec("eps_diluted", 2.1, "usd_per_share", value_text="2.10"), "not_checkable"),
    ("AMZN free cash flow -> not checkable (different definition)", "AMZN", "2026", "Q3",
     spec("free_cash_flow", 1, "usd_billions"), "not_checkable"),
    ("from_value tolerance uses its own text ('14' -> +/-0.5)", "TSLA", "2026", "Q3",
     spec("gross_margin", 15.9, "percent", segment="services and other", basis="from_to_sequential",
          from_value=14, from_value_text="14"), "match"),
    # other companies / fiscal calendars
    ("NVDA Q2 FY2027 revenue 96.2B", "NVDA", "2027", "Q2", spec("revenue", 96.2, "usd_billions"), "match"),
    ("NVDA Q2 FY2027 revenue +106% YoY", "NVDA", "2027", "Q2",
     spec("revenue", 106, "percent", basis="change_pct_yoy"), "match"),
    ("NVDA Q2 FY2027 revenue +106% sequential (false)", "NVDA", "2027", "Q2",
     spec("revenue", 106, "percent", basis="change_pct_sequential"), "mismatch"),
    ("MSFT Q1 FY2027 revenue 92.3B", "MSFT", "2027", "Q1", spec("revenue", 92.3, "usd_billions"), "match"),
    # owner decision 2 Dec: direction-only claims (no number)
    ("TSLA opex increased sequentially (4,353M -> 4,776M)", "TSLA", "2026", "Q3",
     spec("operating_expenses", None, "other", has_number=False, direction="up", basis="change_pct_sequential"), "match"),
    ("TSLA opex decreased sequentially (false)", "TSLA", "2026", "Q3",
     spec("operating_expenses", None, "other", has_number=False, direction="down", basis="change_pct_sequential"), "mismatch"),
    ("TSLA revenue flat year over year (28,046M vs 28,095M)", "TSLA", "2026", "Q3",
     spec("revenue", None, "other", has_number=False, direction="flat", basis="change_pct_yoy"), "match"),
    ("TSLA net income rose, basis unstated (fell both ways: 1,373M yoy; Q2 higher)", "TSLA", "2026", "Q3",
     spec("net_income", None, "other", has_number=False, direction="up", basis="level", basis_explicit=False), "DIRECTION_NI"),
    ("no number and no direction -> not checkable", "TSLA", "2026", "Q3",
     spec("revenue", None, "other", has_number=False), "not_checkable"),
    # Q&A benchmark findings 2 Dec: guidance vs actuals; annual vs derived Q4
    ("TSLA capex guidance >$20B (forward-looking) -> not checkable", "TSLA", "2026", "Q3",
     spec("capex", 20, "usd_billions", qualifier="more_than", forward_looking=True), "not_checkable"),
    ("AAPL FY2026 net sales 478,834M as a full-year claim", "AAPL", "2026", "FY",
     spec("revenue", 478834, "usd_millions", period="fiscal_year"), "match"),
    ("full-year claim with a 10-Q scope -> not checkable", "TSLA", "2026", "Q3",
     spec("revenue", 78.7, "usd_billions", period="fiscal_year"), "not_checkable"),
    # owner decision 2 Dec: figures match + unverifiable wording -> partial
    ("TSLA services margin 14.1->15.9 'all-time high' -> match + partial", "TSLA", "2026", "Q3",
     spec("gross_margin", 15.9, "percent", segment="services and other", basis="from_to_sequential",
          from_value=14.1, from_value_text="14.1", unverifiable_qualifiers="all-time high"), "match+partial"),
]

GUARD_CASES = [  # verify_spec: downgrade an LLM's "basis stated" only when no basis words exist
    ("Tesla's energy gross margins improved from 20.4% to 33.1% in Q3 2026.", True, False),
    ("Tesla's energy gross margin improved year over year from 20.4% to 33.1%.", True, True),
    ("Revenue grew 12% sequentially.", True, True),
    ("Revenue grew 12% versus last year.", True, True),
]

LLM_CASES = [
    ("Tesla's energy gross margins improved from 20.4% to 33.1% in Q3 2026.", "match"),
    ("Tesla's total revenue was roughly 28 billion dollars in Q3 2026.", "match"),
    ("Tesla's net income was 787 million dollars in Q3 2026.", "match"),
    ("Tesla ended Q3 2026 with positive free cash flow of over 1.5 billion dollars.", "match"),
    ("Tesla ended Q3 2026 with cash and investments of over 45 billion dollars.", "match"),
    ("Tesla's R&D expenses increased 69% year over year in Q3 2026.", "match"),
    ("Tesla's automotive gross margin improved to 18.5% in Q3 2026.", "match"),
    ("Tesla's energy gross margin improved year over year from 20.4% to 33.1% in Q3 2026.", "mismatch"),
    ("Tesla's net income was 887 million dollars in Q3 2026.", "mismatch"),
    ("Tesla's automotive margins excluding credits increased sequentially from 16.3% to 18.1% in Q3 2026.", "not_checkable"),
    ("Tesla's operating expenses increased sequentially in Q3 2026.", "match"),
    ("Tesla's services and other margins improved sequentially from 14.1% to 15.9% in Q3 2026, an all-time high.", "match+partial"),
    ("Tesla expects its capital expenditures to be in excess of $20 billion in 2026.", "not_checkable"),
    ("Tesla deployed 13.7 GWh of energy storage in Q3 2026.", "not_checkable"),
    ("Tesla's net income was offset by a Bitcoin mark-to-market gain of approximately 290 million in Q3 2026.", "not_checkable"),
]


def amzn_ytd_expected():
    from numeric_check import _facts
    f = [x for x in _facts() if x["ticker"] == "AMZN" and x["concept"] == "us-gaap:NetCashProvidedByUsedInOperatingActivities"
         and not x["dims"] and x.get("end") == "2026-09-30" and x.get("start") == "2026-01-01"]
    return f[0]["value"] / 1e9 if f else None


if __name__ == "__main__":
    ok = total = 0
    print("Part 1: deterministic (hand-built specs, no API)")
    for desc, t, fy, fp, sp, exp in SPEC_CASES:
        if exp == "AMZN_YTD":
            v = amzn_ytd_expected()
            sp = {**sp, "value": round(v, 1), "value_text": f"{v:.1f}"}
            exp = "match"
        if exp == "DIRECTION_NI":  # expected outcome derived from the facts, not hard-coded
            from numeric_check import metric_value
            q3 = metric_value("TSLA", "net_income", "2026-09-30", None, [])
            q2 = metric_value("TSLA", "net_income", "2026-06-30", None, [])
            y = metric_value("TSLA", "net_income", "2025-09-30", None, [])
            exp = "match" if (q3 > q2 or q3 > y) else "mismatch"
        r = _check_with_spec("", t, fy, fp, sp)
        got = r["status"] + ("+partial" if r.get("unverified_qualifier") else "")
        total += 1
        ok += got == exp
        print(f"  {'OK ' if got == exp else 'XX '} {got:13} (expected {exp:13}) {desc}")
    print("Part 1b: spec guards")
    for claim, llm_says, expected in GUARD_CASES:
        got = verify_spec(claim, {"basis": "change_pct_yoy", "basis_explicit": llm_says})["basis_explicit"]
        total += 1
        ok += got == expected
        print(f"  {'OK ' if got == expected else 'XX '} basis_explicit={got!s:5} (expected {expected!s:5}) {claim[:70]}")
    for claim, fp, key, expected in [
        ("Apple's total net sales for fiscal year 2026 were $478,834 million.", "FY", "period", "fiscal_year"),
        ("Microsoft's revenue in the first quarter of fiscal year 2027 was $92.3 billion.", "Q1", "period", "current_quarter"),
        ("Apple's net sales in the fourth quarter of fiscal 2026 were $114.5 billion.", "FY", "period", "current_quarter"),
        ("Tesla expects capital expenditures in excess of $20 billion in 2026.", "Q3", "forward_looking", True),
        ("Tesla's capital expenditures were $4.7 billion in Q3 2026.", "Q3", "forward_looking", False),
    ]:
        got = verify_spec(claim, {"basis": "level", "period": "current_quarter", "forward_looking": False}, fp)[key]
        total += 1
        ok += got == expected
        print(f"  {'OK ' if got == expected else 'XX '} {key}={got!s:15} (expected {expected!s:15}) {claim[:60]}")
    if "--no-llm" not in sys.argv:
        print("Part 2: end-to-end with the LLM spec step (Tesla dev claims)")
        for claim, exp in LLM_CASES:
            r = check(claim, "TSLA", "2026", "Q3")
            got = r["status"] + ("+partial" if r.get("unverified_qualifier") else "")
            total += 1
            ok += got == exp
            print(f"  {'OK ' if got == exp else 'XX '} {got:13} (expected {exp:13}) {claim[:75]}")
    print(f"\n{ok}/{total} as expected")
    sys.exit(0 if ok == total else 1)
