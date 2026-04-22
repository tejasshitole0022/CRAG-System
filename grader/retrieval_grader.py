from typing import List, Dict
from llm_client import llm_call
from config import cfg


def grade_chunks(query: str, chunks: List[Dict]) -> List[Dict]:
    """LLM-as-judge: score each chunk for relevance."""
    graded = []
    for chunk in chunks:
        prompt = f"""You are a retrieval quality grader. Score the relevance of the retrieved chunk to the query.

Query: {query}

Retrieved Chunk:
{chunk['text']}

Is this chunk relevant to answering the query? Respond with ONLY a score from 0.0 to 1.0, where:
- 1.0 = directly answers the query
- 0.5 = partially relevant
- 0.0 = irrelevant

Score:"""
        response = llm_call(prompt)
        try:
            score = float(response.strip())
        except:
            score = 0.5
        graded.append({**chunk, "relevance_score": score})
    return graded


def classify_retrieval_quality(graded_chunks: List[Dict]) -> str:
    """Classify overall retrieval quality: HIGH, LOW, or NONE."""
    if not graded_chunks:
        return "NONE"
    avg_score = sum(c["relevance_score"] for c in graded_chunks) / len(graded_chunks)
    high_thresh = cfg["retrieval"]["confidence_threshold_high"]
    low_thresh = cfg["retrieval"]["confidence_threshold_low"]
    
    if avg_score >= high_thresh:
        return "HIGH"
    elif avg_score >= low_thresh:
        return "LOW"
    else:
        return "NONE"
