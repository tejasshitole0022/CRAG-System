import os
from typing import List, Dict
from tavily import TavilyClient
from config import cfg

_client = None

def _get_client():
    global _client
    if _client is None:
        _client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    return _client


def web_search(query: str) -> List[Dict]:
    client = _get_client()
    max_results = cfg["web_search"]["max_results"]
    response = client.search(query=query, max_results=max_results)
    chunks = []
    for r in response.get("results", []):
        chunks.append({
            "text": r.get("content", ""),
            "metadata": {"source": r.get("url", ""), "title": r.get("title", "")},
            "relevance_score": r.get("score", 0.5)
        })
    return chunks
