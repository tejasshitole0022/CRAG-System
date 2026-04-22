from typing import List, Dict
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from config import cfg

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        vs = cfg["vector_store"]
        emb_model = cfg["embeddings"]["model"]
        ef = SentenceTransformerEmbeddingFunction(model_name=emb_model)
        _client = chromadb.PersistentClient(path=vs["persist_dir"])
        _collection = _client.get_or_create_collection(
            name=vs["collection_name"],
            embedding_function=ef
        )
    return _collection


def embed_and_store(chunks: List[Dict]):
    col = _get_collection()
    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    ids = [f"doc_{i}" for i in range(col.count(), col.count() + len(chunks))]
    col.add(documents=texts, metadatas=metadatas, ids=ids)
    print(f"Stored {len(chunks)} chunks. Total: {col.count()}")


def vector_search(query: str, top_k: int = 6) -> List[Dict]:
    col = _get_collection()
    results = col.query(query_texts=[query], n_results=top_k)
    chunks = []
    for text, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({"text": text, "metadata": meta})
    return chunks
