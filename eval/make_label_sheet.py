"""
make_label_sheet.py - export call claims to a CSV for BLIND hand-labelling.

The judge's verdicts are deliberately NOT included: seeing the model's answer
first anchors the labeller toward agreeing with it, which inflates agreement.

Fill in, per row (open the filings in a browser to check):
  gold_verdict   grounded | partial | ungrounded | contradicted   (Rules A/B apply)
  gold_type      numeric | temporal | qualitative
  gold_evidence  where you found it, e.g. "Q3 10-Q, Item 2, gross margin para" (blank if none)
  notes          anything ambiguous

Usage: python eval/make_label_sheet.py data/claims/<call>.json  -> eval/labels_<call>.csv
       (never overwrites an existing sheet)
"""

import csv
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main(path):
    doc = json.load(open(path, encoding="utf-8"))
    stem = os.path.basename(path).replace(".json", "")
    out = os.path.join(ROOT, "eval", f"labels_{stem}.csv")
    if os.path.exists(out):
        sys.exit(f"{out} exists; not overwriting your labels.")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "time", "ticker", "period", "forward_looking", "sentence_as_spoken",
                    "claim", "gold_verdict", "gold_type", "gold_evidence", "notes"])
        for c in sorted(doc["claims"], key=lambda c: c["start"]):
            w.writerow([c["claim_id"], f"{int(c['start'] // 60):02d}:{int(c['start'] % 60):02d}",
                        doc["ticker"], f"{doc['fiscal_period']} FY{doc['fiscal_year']}",
                        c["forward_looking"], c["sentence"], c["claim"], "", "", "", ""])
    print(f"{len(doc['claims'])} claims -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
