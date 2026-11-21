"""
chunk.py - parsed filings (data/parsed/*.json) -> retrieval units.

Writes:
  data/chunks/chunks.jsonl   what we SEARCH over (embedded + BM25-indexed)
      chunk_type "text"      : consecutive paragraphs within one section,
                               packed up to ~MAX_CHARS characters
      chunk_type "table_row" : one self-contained sentence per table row,
                               with units, column periods and the row path
  data/chunks/tables.jsonl   PARENT tables (markdown), what the JUDGE reads
                             when a table_row is retrieved (parent-document
                             retrieval: small units to search, full context to judge)

WHY:
- Element-based chunking (Jimeno Yepes et al. 2024, arXiv 2402.05131):
  respect document structure; never merge two sections; keep tables whole.
- Every chunk starts with a context header (company, form, fiscal period,
  period-end date, section). A sentence like "revenue increased 12%" is
  useless to retrieval unless it says whose revenue and for which period.
- Table rows become sentences because embedding models are trained on
  sentences, not on grids of numbers.
"""

import glob
import json
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
IN_DIR = os.path.join(ROOT, "data", "parsed")
OUT_DIR = os.path.join(ROOT, "data", "chunks")

MAX_CHARS = 1200        # ~250-300 tokens: small enough to be specific
MIN_CHARS = 200         # merge tiny paragraphs with neighbours
MAX_TABLE_CHARS = 6000  # cap on the parent table shown to the judge

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"“])")


def context_header(meta, part, item):
    period = f"{meta['fiscal_period']} FY{meta['fiscal_year']}" if meta["fiscal_period"] != "FY" \
        else f"FY{meta['fiscal_year']} annual"
    section = ", ".join(x for x in [part, item] if x)
    return (f"[{meta['ticker']} {meta['form']} | {period} | period ended {meta['period_end']}"
            f" | {section}]")


def base_meta(meta, part, item):
    return {
        "ticker": meta["ticker"], "company": meta["company"], "form": meta["form"],
        "fiscal_year": meta["fiscal_year"], "fiscal_period": meta["fiscal_period"],
        "period_end": meta["period_end"], "filing_date": meta["filing_date"],
        "source_file": meta["source_file"],
        "part": part or "", "item": item or "",
    }


def split_long(text, limit=MAX_CHARS):
    if len(text) <= limit:
        return [text]
    out, cur = [], ""
    for s in SENT_SPLIT.split(text):
        if cur and len(cur) + len(s) + 1 > limit:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def text_chunks(doc):
    meta, chunks = doc["meta"], []
    buf, key = [], None

    def flush():
        if not buf:
            return
        part, item = key
        body = " ".join(buf)
        for piece in split_long(body):
            chunks.append({**base_meta(meta, part, item), "chunk_type": "text",
                           "body": piece,
                           "text": f"{context_header(meta, part, item)} {piece}"})
        buf.clear()

    for b in doc["blocks"]:
        if b["type"] != "text":
            continue
        k = (b["part"], b["item"])
        if k != key:
            flush()
            key = k
        if buf and sum(len(x) for x in buf) + len(b["text"]) > MAX_CHARS \
                and sum(len(x) for x in buf) >= MIN_CHARS:
            flush()
        buf.append(b["text"])
    flush()
    return chunks


def table_markdown(t):
    cols = t["columns"] if any(c.strip() for c in t["columns"]) else [f"col{i+1}" for i in range(len(t["columns"]))]
    lines = []
    if t["title"]:
        lines.append(f"Table: {t['title']}")
    if t["units"]:
        lines.append(f"Units: {t['units']}")
    for n in t.get("header_notes", []):
        if n and n != t["units"]:
            lines.append(f"Note: {n}")
    lines.append("| Line item | " + " | ".join(cols) + " |")
    lines.append("|---" * (len(cols) + 1) + "|")
    for r in t["rows"]:
        rc = r.get("cols")
        if rc and len(rc) < len(cols):
            # narrow row: put each value under its own column, blanks elsewhere
            pos, nxt = {}, 0
            for c, v in zip(rc, r["values"]):
                i = cols.index(c, nxt)  # next column with this label, left to right
                pos[i], nxt = v, i + 1
            vals = [pos.get(i, "") for i in range(len(cols))]
        else:
            vals = r["values"] + [""] * (len(cols) - len(r["values"]))
        lines.append(f"| {r['label']} | " + " | ".join(vals[:len(cols)]) + " |")
    md = "\n".join(lines)
    return md if len(md) <= MAX_TABLE_CHARS else md[:MAX_TABLE_CHARS] + "\n...(table truncated)"


def table_chunks(doc):
    meta = doc["meta"]
    rows_out, parents = [], []
    stem = meta["source_file"].replace(".htm", "")
    for t in (b for b in doc["blocks"] if b["type"] == "table"):
        parent_id = f"{stem}::{t['table_id']}"
        head = context_header(meta, t["part"], t["item"])
        parents.append({**base_meta(meta, t["part"], t["item"]), "parent_id": parent_id,
                        "title": t["title"], "units": t["units"],
                        "markdown": f"{head}\n{table_markdown(t)}"})
        section_label = ""
        for r in t["rows"]:
            if not r["values"]:
                section_label = r["label"].rstrip(":")
                continue
            cols = r.get("cols")
            if cols:
                pairs = "; ".join(f"{c}: {v}" for c, v in zip(cols, r["values"]))
            else:
                hdr = " / ".join(t.get("header_notes", [])[:2])
                pairs = (f"(columns: {hdr}) " if hdr else "") + "; ".join(r["values"])
            label = " > ".join(x for x in [section_label, r["label"]] if x) or "(unlabelled row)"
            where = f"{t['title']}" + (f" ({t['units']})" if t["units"] else "")
            body = f"{where}. {label}: {pairs}"
            rows_out.append({**base_meta(meta, t["part"], t["item"]), "chunk_type": "table_row",
                             "parent_id": parent_id, "body": body,
                             "text": f"{head} {body}"})
    return rows_out, parents


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_chunks, all_parents = [], []
    for p in sorted(glob.glob(os.path.join(IN_DIR, "*.json"))):
        doc = json.load(open(p, encoding="utf-8"))
        tc = text_chunks(doc)
        rc, parents = table_chunks(doc)
        all_chunks += tc + rc
        all_parents += parents
        print(f"{doc['meta']['ticker']:5} {doc['meta']['form']:5} {doc['meta']['fiscal_period']} "
              f"FY{doc['meta']['fiscal_year']}: {len(tc):4} text chunks, {len(rc):5} table rows, "
              f"{len(parents):3} tables")
    for i, c in enumerate(all_chunks):
        c["id"] = f"c{i:06d}"
    with open(os.path.join(OUT_DIR, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT_DIR, "tables.jsonl"), "w", encoding="utf-8") as f:
        for t in all_parents:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    n_text = sum(c["chunk_type"] == "text" for c in all_chunks)
    lens = sorted(len(c["body"]) for c in all_chunks if c["chunk_type"] == "text")
    print(f"\nTOTAL: {len(all_chunks)} chunks ({n_text} text, {len(all_chunks) - n_text} table rows), "
          f"{len(all_parents)} parent tables")
    print(f"text chunk length (chars): median {lens[len(lens)//2]}, "
          f"p10 {lens[len(lens)//10]}, p90 {lens[9*len(lens)//10]}, max {lens[-1]}")


if __name__ == "__main__":
    main()
