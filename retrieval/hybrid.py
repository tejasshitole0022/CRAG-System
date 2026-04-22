from typing import List, Dict
from rank_bm25 import BM25Okapi
from ingestion.embedder import vector_search
from config import cfg


# In-memory BM25 index built from ChromaDB docs at query time
def _get_all_chunks() -> List[Dict]:
    from ingestion.embedder import _get_collection
    col = _get_collection()
    total = col.count()
    if total == 0:
        return []
    results = col.get(limit=total)
    return [{"text": t, "metadata": m} for t, m in zip(results["documents"], results["metadatas"])]


def bm25_search(query: str, top_k: int = 6) -> List[Dict]:
    chunks = _get_all_chunks()
    if not chunks:
        return []
    tokenized = [c["text"].lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.lower().split())
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{"text": chunks[i]["text"], "metadata": chunks[i]["metadata"], "score": scores[i]} for i in top_indices]


def reciprocal_rank_fusion(bm25_results: List[Dict], vector_results: List[Dict], k: int = 60) -> List[Dict]:
    """Merge BM25 and vector results using RRF."""
    scores = {}
    all_chunks = {}

    for rank, chunk in enumerate(bm25_results):
        key = chunk["text"][:100]
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
        all_chunks[key] = chunk

    for rank, chunk in enumerate(vector_results):
        key = chunk["text"][:100]
        scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
        all_chunks[key] = chunk

    ranked = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return [all_chunks[key] for key in ranked]


def hybrid_search(query: str) -> List[Dict]:
    top_k = cfg["retrieval"]["top_k"]
    bm25_results = bm25_search(query, top_k)
    vector_results = vector_search(query, top_k)
    fused = reciprocal_rank_fusion(bm25_results, vector_results)
    return fused[:top_k]
