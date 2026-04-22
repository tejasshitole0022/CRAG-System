import os
from pathlib import Path
from typing import List, Dict

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter


def load_documents(path: str) -> List[Dict]:
    """Load PDFs, DOCX, TXT from a file or directory."""
    p = Path(path)
    if p.is_file():
        reader = SimpleDirectoryReader(input_files=[str(p)])
    else:
        reader = SimpleDirectoryReader(input_dir=str(p))
    docs = reader.load_data()
    return docs


def chunk_documents(docs, chunk_size=512, chunk_overlap=64) -> List[Dict]:
    """Semantic chunking using sentence splitter."""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes = splitter.get_nodes_from_documents(docs)
    chunks = []
    for node in nodes:
        chunks.append({
            "text": node.text,
            "metadata": node.metadata or {}
        })
    return chunks
