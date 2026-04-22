from llm_client import llm_call


def rewrite_query(query: str) -> str:
    """HyDE: generate a hypothetical answer, then use it as the new query."""
    prompt = f"""You are a query rewriter for a RAG system.

Original query: {query}

Step 1: Write a hypothetical ideal answer to this query (2-3 sentences).
Step 2: Rewrite the original query to be more specific and document-like.

Return ONLY the rewritten query, nothing else."""
    return llm_call(prompt)


def decompose_query(query: str) -> list:
    """Break a complex multi-hop query into sub-queries."""
    prompt = f"""Break this complex question into 2-3 simpler sub-questions that can be answered independently.

Question: {query}

Return each sub-question on a new line, numbered. Return ONLY the sub-questions."""
    response = llm_call(prompt)
    lines = [l.strip() for l in response.split("\n") if l.strip()]
    sub_queries = []
    for line in lines:
        # strip numbering like "1." or "1)"
        clean = line.lstrip("0123456789.)- ").strip()
        if clean:
            sub_queries.append(clean)
    return sub_queries if sub_queries else [query]
