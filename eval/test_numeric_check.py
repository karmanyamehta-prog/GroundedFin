"""
test_numeric_check.py - regression tests for src/numeric_check.py (D1).

Expected outcomes were derived by hand from the Tesla Q2/Q3 FY2026 10-Q XBRL
facts. These are DEVELOPER tests written alongside the code: they show the
logic works on known cases, they are not an accuracy estimate.

Run: python eval/test_numeric_check.py   (needs GEMINI_API_KEY; specs are cached)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from numeric_check import check  # noqa: E402

CASES = [
    # true claims
    ("Tesla's energy gross margins improved from 20.4% to 33.1% in Q3 2026.", "match"),  # basis unstated -> sequential
    ("Tesla's total revenue was roughly 28 billion dollars in Q3 2026.", "match"),
    ("Tesla's net income was 787 million dollars in Q3 2026.", "match"),
    ("Tesla ended Q3 2026 with positive free cash flow of over 1.5 billion dollars.", "match"),  # quarter from YTD
    ("Tesla ended Q3 2026 with cash and investments of over 45 billion dollars.", "match"),
    ("Tesla's services and other gross margin improved sequentially from 14.1% to 15.9% in Q3 2026.", "match"),
    ("Tesla's R&D expenses increased 69% year over year in Q3 2026.", "match"),
    # false claims (planted errors / wrong basis)
    ("Tesla's energy gross margin improved year over year from 20.4% to 33.1% in Q3 2026.", "mismatch"),
    ("Tesla's net income was 887 million dollars in Q3 2026.", "mismatch"),
    # must NOT be checked (would risk false contradictions)
    ("Tesla's automotive margins excluding credits increased sequentially from 16.3% to 18.1% in Q3 2026.", "not_checkable"),
    ("Tesla deployed 13.7 GWh of energy storage in Q3 2026.", "not_checkable"),
    ("Tesla's net income was offset by a Bitcoin mark-to-market gain of approximately 290 million in Q3 2026.", "not_checkable"),
    ("Tesla's energy margin improved thanks to 526 million dollars of tariff refunds in Q3 2026.", "not_checkable"),
]

if __name__ == "__main__":
    ok = 0
    for claim, expected in CASES:
        got = check(claim, "TSLA", "2026", "Q3")["status"]
        ok += got == expected
        print(f"{'OK ' if got == expected else 'XX '} {got:13} (expected {expected:13}) {claim[:75]}")
    print(f"\n{ok}/{len(CASES)} as expected")
    sys.exit(0 if ok == len(CASES) else 1)
