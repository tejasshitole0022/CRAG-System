# Adaptive CRAG — Self-Correcting RAG Pipeline

## Setup

```bash
cd adaptive-crag
pip install -r requirements.txt
```

Add your keys to `.env`:
```
GROQ_API_KEY=your_key_here
TAVILY_API_KEY=your_key_here   # optional, only needed for web fallback
```

## Usage

### 1. Ingest documents
```bash
python -m ingestion.ingest /path/to/your/docs
```

### 2. Run Streamlit UI
```bash
streamlit run ui/app.py
```

### 3. Run FastAPI server
```bash
cd api && uvicorn main:app --reload
# API docs at http://localhost:8000/docs
```

## Pipeline Flow
```
Query → Hybrid Retrieval (BM25 + Vector) → Reranker → LLM Grader
      → HIGH confidence → Generate → Hallucination Check → Answer
      → LOW confidence  → HyDE Rewrite → Re-retrieve
      → NO relevant     → Tavily Web Search → Generate
```

## Tech Stack
- LLM: Groq (Llama3) — free
- Embeddings: HuggingFace BAAI/bge-small-en-v1.5 — free, local
- Vector DB: ChromaDB — free, local
- Reranker: FlashRank — free, local
- Web Search: Tavily — free tier
- Orchestration: LangGraph
