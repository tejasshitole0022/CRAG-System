from typing import List, Dict
from flashrank import Ranker, RerankRequest
from config import cfg

_ranker = None

def _get_ranker():
    global _ranker
    if _ranker is None:
        _ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="/tmp/flashrank")
    return _ranker


def rerank(query: str, chunks: List[Dict]) -> List[Dict]:
    if not cfg["reranker"]["enabled"] or not chunks:
        return chunks
    ranker = _get_ranker()
    passages = [{"id": i, "text": c["text"], "meta": c.get("metadata", {})} for i, c in enumerate(chunks)]
    request = RerankRequest(query=query, passages=passages)
    results = ranker.rerank(request)
    reranked = []
    for r in results:
        original = chunks[r["id"]]
        reranked.append({**original, "rerank_score": r["score"]})
    return reranked
