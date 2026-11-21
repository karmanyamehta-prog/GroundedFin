"""
index.py - build the two search indexes over data/chunks/chunks.jsonl.

1. Dense index (meaning-based): bge-small-en-v1.5 embeddings in ChromaDB,
   with metadata (ticker, form, fiscal_year, fiscal_period, chunk_type, ...)
   so retrieval can be filtered to one company / period.
2. Sparse index (word-based): BM25 over the same chunks, pickled to disk.

WHY BOTH (hybrid retrieval, decision D2):
Dense embeddings match meaning ("zero debt" ~ "no outstanding long-term
debt") but are weak at exact tokens: numbers, tickers, line-item names.
BM25 is the opposite. retrieve.py fuses the two rankings (reciprocal rank
fusion), which is the standard way to get the strengths of both.

Embedding model: BAAI/bge-small-en-v1.5 (C-Pack, Xiao et al. 2023), ~130 MB,
384-dim. Normalised vectors + cosine distance.

Usage: python src/index.py        (rebuilds both indexes, ~minutes on CPU)
"""

import json
import os
import pickle
import re
import time

ROOT = os.path.join(os.path.dirname(__file__), "..")
CHUNKS = os.path.join(ROOT, "data", "chunks", "chunks.jsonl")
CHROMA_DIR = os.path.join(ROOT, "chroma_db")
BM25_PATH = os.path.join(ROOT, "data", "chunks", "bm25.pkl")
COLLECTION = "filings"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# BGE convention: an instruction prefix on QUERIES only (not on documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

META_KEYS = ["ticker", "company", "form", "fiscal_year", "fiscal_period", "period_end",
             "filing_date", "source_file", "part", "item", "chunk_type", "parent_id"]


def tokenize(text):
    """BM25 tokenizer: lowercase words and numbers; '28,046' -> '28046'."""
    text = text.lower().replace(",", "")
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text)


def load_chunks():
    with open(CHUNKS, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def get_collection():
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build():
    import chromadb
    from rank_bm25 import BM25Okapi

    chunks = load_chunks()
    print(f"{len(chunks)} chunks loaded")

    t0 = time.time()
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "ids": [c["id"] for c in chunks]}, f)
    print(f"BM25 index built in {time.time() - t0:.1f}s -> {BM25_PATH}")

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    model = get_embedder()
    t0 = time.time()
    B = 256
    for i in range(0, len(chunks), B):
        batch = chunks[i:i + B]
        vecs = model.encode([c["text"] for c in batch], batch_size=64,
                            normalize_embeddings=True, show_progress_bar=False)
        col.add(ids=[c["id"] for c in batch],
                embeddings=vecs.tolist(),
                documents=[c["text"] for c in batch],
                metadatas=[{k: (c.get(k) or "") for k in META_KEYS} for c in batch])
        done = i + len(batch)
        if done % 2048 < B or done == len(chunks):
            rate = done / (time.time() - t0)
            print(f"  embedded {done}/{len(chunks)} ({rate:.0f} chunks/s)")
    print(f"Chroma collection '{COLLECTION}': {col.count()} vectors in {time.time() - t0:.0f}s -> {CHROMA_DIR}")


if __name__ == "__main__":
    build()
