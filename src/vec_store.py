"""
src/vectorstore.py
The ONE place where the Chroma vector database is defined.
Both ingest.py and retriever.py import get_vector_store() from here.
"""

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import base_dir

COLLECTION_NAME = "medical_report"


def get_vector_store() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str( base_dir / "chroma_db"),
    )