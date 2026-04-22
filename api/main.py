from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
from graph.pipeline import run_pipeline
from ingestion.ingest import ingest

app = FastAPI(title="Adaptive CRAG API")


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict]
    retrieval_path: str
    hallucination_flag: bool
    retrieval_quality: str


class IngestRequest(BaseModel):
    path: str


@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest):
    try:
        result = run_pipeline(req.query)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def ingest_endpoint(req: IngestRequest):
    try:
        count = ingest(req.path)
        return {"status": "success", "chunks_ingested": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
