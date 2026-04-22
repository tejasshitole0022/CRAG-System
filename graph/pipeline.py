from typing import TypedDict, List, Dict, Optional
from langgraph.graph import StateGraph, END


class CRAGState(TypedDict):
    query: str
    rewritten_query: str
    chunks: List[Dict]
    graded_chunks: List[Dict]
    retrieval_quality: str  # HIGH | LOW | NONE
    answer: str
    sources: List[Dict]
    hallucination_flag: bool
    retrieval_path: str     # direct | rewrite | web
    loop_count: int


def retrieve_node(state: CRAGState) -> CRAGState:
    from retrieval.hybrid import hybrid_search
    from reranker.reranker import rerank
    q = state.get("rewritten_query") or state["query"]
    chunks = hybrid_search(q)
    chunks = rerank(q, chunks)
    return {**state, "chunks": chunks}


def grade_node(state: CRAGState) -> CRAGState:
    from grader.retrieval_grader import grade_chunks, classify_retrieval_quality
    graded = grade_chunks(state["query"], state["chunks"])
    quality = classify_retrieval_quality(graded)
    return {**state, "graded_chunks": graded, "retrieval_quality": quality}


def rewrite_node(state: CRAGState) -> CRAGState:
    from rewriter.query_rewriter import rewrite_query
    new_query = rewrite_query(state["query"])
    loop = state.get("loop_count", 0) + 1
    return {**state, "rewritten_query": new_query, "loop_count": loop, "retrieval_path": "rewrite"}


def web_search_node(state: CRAGState) -> CRAGState:
    from fallback.web_search import web_search
    chunks = web_search(state["query"])
    return {**state, "chunks": chunks, "graded_chunks": chunks, "retrieval_path": "web"}


def generate_node(state: CRAGState) -> CRAGState:
    from generator.answer_gen import generate_answer
    chunks = state["graded_chunks"] or state["chunks"]
    # Use only high-confidence chunks if available
    high_conf = [c for c in chunks if c.get("relevance_score", 1.0) >= 0.5]
    use_chunks = high_conf if high_conf else chunks
    result = generate_answer(state["query"], use_chunks)
    path = state.get("retrieval_path", "direct")
    return {**state, "answer": result["answer"], "sources": result["sources"], "retrieval_path": path}


def hallucination_node(state: CRAGState) -> CRAGState:
    from checker.hallucination import check_hallucination
    chunks = state["graded_chunks"] or state["chunks"]
    result = check_hallucination(state["answer"], chunks)
    return {**state, "hallucination_flag": result["hallucination_flag"]}


def route_after_grading(state: CRAGState) -> str:
    from config import cfg
    quality = state["retrieval_quality"]
    loop = state.get("loop_count", 0)
    max_loops = cfg["retrieval"]["max_rewrite_loops"]

    if quality == "HIGH":
        return "generate"
    elif quality == "LOW" and loop < max_loops:
        return "rewrite"
    else:
        return "web_search"


def build_graph():
    graph = StateGraph(CRAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("generate", generate_node)
    graph.add_node("hallucination_check", hallucination_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", route_after_grading, {
        "generate": "generate",
        "rewrite": "rewrite",
        "web_search": "web_search",
    })
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("web_search", "generate")
    graph.add_edge("generate", "hallucination_check")
    graph.add_edge("hallucination_check", END)

    return graph.compile()


pipeline = build_graph()


def run_pipeline(query: str) -> Dict:
    initial_state = CRAGState(
        query=query,
        rewritten_query="",
        chunks=[],
        graded_chunks=[],
        retrieval_quality="",
        answer="",
        sources=[],
        hallucination_flag=False,
        retrieval_path="direct",
        loop_count=0,
    )
    result = pipeline.invoke(initial_state)
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "retrieval_path": result["retrieval_path"],
        "hallucination_flag": result["hallucination_flag"],
        "retrieval_quality": result["retrieval_quality"],
    }
