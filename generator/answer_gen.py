from typing import List, Dict
from llm_client import llm_call


def generate_answer(query: str, chunks: List[Dict]) -> Dict:
    context = "\n\n".join([
        f"[Source {i+1}: {c['metadata'].get('source', c['metadata'].get('file_name', 'unknown'))}]\n{c['text']}"
        for i, c in enumerate(chunks)
    ])
    prompt = f"""You are a precise question-answering assistant. Answer the query using ONLY the provided context.
If the context does not contain enough information, say "I don't have enough information to answer this."

Context:
{context}

Query: {query}

Rules:
- Answer directly and concisely
- Cite sources as [Source N] inline
- Do NOT add information not in the context

Answer:"""
    answer = llm_call(prompt)
    sources = [
        {"index": i+1, "source": c["metadata"].get("source", c["metadata"].get("file_name", "unknown"))}
        for i, c in enumerate(chunks)
    ]
    return {"answer": answer, "sources": sources}
