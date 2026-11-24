"""
retrieve.py - hybrid retrieval: claim -> top-k filing evidence.

Pipeline:
  1. Metadata filter (ticker, optional fiscal_year / fiscal_period / form).
     For earnings-call claims these come from the call itself (we know it is
     Tesla's Q3 FY2026 call), not from guessing them out of the claim text.
  2. Dense search: bge-small query embedding -> Chroma, through LlamaIndex's
     ChromaVectorStore (the "thin LlamaIndex layer").
  3. Sparse search: BM25 over the same filtered chunks.
  4. Reciprocal Rank Fusion (Cormack et al. 2009): score = sum 1/(k + rank).
     Ranks, not raw scores, because cosine and BM25 scores are on different scales.
  5. Evidence assembly for the judge: a retrieved table_row is replaced by its
     whole parent table (parent-document retrieval), deduplicated.
"""

import json
import os
import pickle
from functools import lru_cache

import numpy as np

from index import (BM25_PATH, CHUNKS, QUERY_PREFIX, ROOT, get_collection,
                   get_embedder, tokenize)

TABLES = os.path.join(ROOT, "data", "chunks", "tables.jsonl")
RRF_K = 60
CANDIDATES = 50


@lru_cache(maxsize=1)
def _resources():
    chunks = {}
    with open(CHUNKS, encoding="utf-8") as f:
        for l in f:
            c = json.loads(l)
            chunks[c["id"]] = c
    tables = {}
    with open(TABLES, encoding="utf-8") as f:
        for l in f:
            t = json.loads(l)
            tables[t["parent_id"]] = t
    with open(BM25_PATH, "rb") as f:
        bm = pickle.load(f)
    return chunks, tables, bm["bm25"], bm["ids"], get_embedder(), get_collection()


def _matches(c, filters):
    for k, v in filters.items():
        if not v:
            continue
        if isinstance(v, (list, tuple, set)):
            if c.get(k) not in v:
                return False
        elif c.get(k) != v:
            return False
    return True


def call_scope(ticker, fiscal_year, fiscal_period, n_previous=1):
    """Source files for an earnings call: the filing for that period plus the
    n_previous filings before it (by period end), so sequential (QoQ)
    comparisons can be checked. Owner decision, 21 Nov 2026."""
    from datetime import datetime
    chunks = _resources()[0]
    files = {}
    for c in chunks.values():
        if c["ticker"] == ticker:
            end = datetime.strptime(c["period_end"].replace(",", ", ").replace("  ", " "), "%B %d, %Y")
            files[c["source_file"]] = (end, c["fiscal_year"], c["fiscal_period"])
    ordered = sorted(files.items(), key=lambda x: x[1][0])
    idx = next((i for i, (_, (_, fy, fp)) in enumerate(ordered)
                if fy == str(fiscal_year) and fp == fiscal_period), None)
    if idx is None:
        raise ValueError(f"No downloaded filing for {ticker} {fiscal_period} FY{fiscal_year}. "
                         f"Available: {[(fy, fp) for _, (_, fy, fp) in ordered]}")
    return [f for f, _ in ordered[max(0, idx - n_previous): idx + 1]]


def dense_search(query, filters, n=CANDIDATES):
    from llama_index.core.vector_stores.types import (MetadataFilter, MetadataFilters,
                                                      VectorStoreQuery)
    from llama_index.vector_stores.chroma import ChromaVectorStore

    _, _, _, _, model, col = _resources()
    qvec = model.encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    store = ChromaVectorStore(chroma_collection=col)
    from llama_index.core.vector_stores.types import FilterOperator
    mf = [MetadataFilter(key=k, value=list(v), operator=FilterOperator.IN)
          if isinstance(v, (list, tuple, set)) else MetadataFilter(key=k, value=v)
          for k, v in filters.items() if v]
    res = store.query(VectorStoreQuery(query_embedding=qvec, similarity_top_k=n,
                                       filters=MetadataFilters(filters=mf) if mf else None))
    return list(res.ids)


def sparse_search(query, filters, n=CANDIDATES):
    chunks, _, bm25, ids, _, _ = _resources()
    scores = bm25.get_scores(tokenize(query))
    allowed = np.array([_matches(chunks[i], filters) for i in ids])
    scores = np.where(allowed, scores, -np.inf)
    top = np.argsort(-scores)[:n]
    return [ids[i] for i in top if np.isfinite(scores[i]) and scores[i] > 0]


def retrieve(query, ticker=None, fiscal_year=None, fiscal_period=None, form=None,
             source_files=None, k=5, mode="hybrid"):
    """Return the top-k chunks (dicts) with rank info. mode: hybrid|dense|sparse.
    source_files: restrict to these filings (e.g. from call_scope())."""
    chunks = _resources()[0]
    filters = {"ticker": ticker, "fiscal_year": fiscal_year,
               "fiscal_period": fiscal_period, "form": form, "source_file": source_files}
    dense = dense_search(query, filters) if mode in ("hybrid", "dense") else []
    sparse = sparse_search(query, filters) if mode in ("hybrid", "sparse") else []
    fused = {}
    for ranking, name in ((dense, "dense"), (sparse, "sparse")):
        for r, cid in enumerate(ranking):
            e = fused.setdefault(cid, {"rrf": 0.0, "dense_rank": None, "sparse_rank": None})
            e["rrf"] += 1.0 / (RRF_K + r + 1)
            e[f"{name}_rank"] = r + 1
    top = sorted(fused.items(), key=lambda x: -x[1]["rrf"])[:k]
    return [{**chunks[cid], **info} for cid, info in top]


def evidence_for_judge(hits, max_items=4):
    """Turn hits into judge evidence: table rows -> whole parent table (dedup)."""
    tables = _resources()[1]
    out, seen = [], set()
    for h in hits:
        key = h.get("parent_id") or h["id"]
        if key in seen:
            continue
        seen.add(key)
        meta = {"ticker": h["ticker"], "form": h["form"],
                "fiscal_period": f"{h['fiscal_period']} FY{h['fiscal_year']}",
                "period_end": h["period_end"], "section": h["item"]}
        if h["chunk_type"] == "table_row" and h.get("parent_id") in tables:
            text = tables[h["parent_id"]]["markdown"]
        else:
            text = h["text"]
        out.append({"id": h["id"], **meta, "text": text})
        if len(out) >= max_items:
            break
    return out


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Total revenues for the third quarter were about 28 billion dollars"
    for h in retrieve(q, ticker="TSLA", fiscal_year="2026", fiscal_period="Q3"):
        print(f"{h['id']} rrf={h['rrf']:.4f} dense#{h['dense_rank']} sparse#{h['sparse_rank']} "
              f"[{h['chunk_type']}] {h['text'][:200]}")
