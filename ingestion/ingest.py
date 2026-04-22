from ingestion.loader import load_documents, chunk_documents
from ingestion.embedder import embed_and_store


def ingest(path: str):
    print(f"Loading documents from: {path}")
    docs = load_documents(path)
    print(f"Loaded {len(docs)} documents. Chunking...")
    chunks = chunk_documents(docs)
    print(f"Created {len(chunks)} chunks. Embedding & storing...")
    embed_and_store(chunks)
    print("Ingestion complete.")
    return len(chunks)


if __name__ == "__main__":
    import sys
    ingest(sys.argv[1])
