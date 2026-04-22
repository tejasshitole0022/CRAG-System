from typing import List, Dict
from llm_client import llm_call


def check_hallucination(answer: str, chunks: List[Dict]) -> Dict:
    context = "\n\n".join([c["text"] for c in chunks])
    prompt = f"""You are a hallucination detector. Check if the answer is fully grounded in the provided context.

Context:
{context}

Answer:
{answer}

Is every claim in the answer supported by the context above?
Respond with ONLY: GROUNDED or HALLUCINATED, followed by a one-line reason.

Example: GROUNDED - All claims are directly supported by the context.
Example: HALLUCINATED - The answer mentions X which is not in the context."""
    response = llm_call(prompt)
    is_grounded = response.upper().startswith("GROUNDED")
    return {
        "grounded": is_grounded,
        "hallucination_flag": not is_grounded,
        "reason": response
    }
