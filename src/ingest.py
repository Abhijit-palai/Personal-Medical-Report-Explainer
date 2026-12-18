"""
This file to load data to Vector store (Chroma)
"""
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import base_dir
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

embeddings = HuggingFaceEmbeddings(
    model_name = 'sentence-transformers/all-MiniLM-L6-v2'
)

vec_store = Chroma(
    persist_directory='medical_report.db',
    embedding_function = embeddings ,
    collection_name='medical_report'
)

vec_store.reset_collection()
vec_store.add_documents(chunks)
