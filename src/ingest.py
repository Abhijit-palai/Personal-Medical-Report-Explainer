"""
This file to load data to Vector store (Chroma)
"""
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import base_dir
from src.vec_store import get_vector_store
import json
from langchain_chroma import Chroma

JSON_DIR = base_dir / "data" / "lab_tests" / "json"

docs = []
for f in JSON_DIR.glob("*.json"):
    d = json.loads(f.read_text(encoding="utf-8"))
    docs.append(Document(
        page_content=d["text"],
        metadata={"title": d["title"], "url": d["url"], "source": d["source"]},
    ))


splitter = RecursiveCharacterTextSplitter(
    chunk_size = 800,
    chunk_overlap = 150
)

chunks = splitter.split_documents(docs)

def main():
    if not docs:
        raise SystemExit(f"No JSON files found in {JSON_DIR}. Run the scraper first.")
    print(f"Loaded {len(docs)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks")

    vec_store = get_vector_store()
    vec_store.reset_collection()  # avoid duplicates on re-run
    vec_store.add_documents(chunks)
    print(f"Stored {len(chunks)} chunks")
