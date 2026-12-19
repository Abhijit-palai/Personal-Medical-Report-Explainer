"""
Checks what is inside the vector database and what a question retrieves.
Use it when the bot says "I couldn't find this in my sources".

"""

from collections import Counter

from src.config import CHROMA_DIR
from src.vec_store import get_vector_store

store = get_vector_store()
col = store._collection  # the raw Chroma collection

# 1. Is the database there and filled?
total = col.count()
print(f"Database folder : {CHROMA_DIR} (exists: {CHROMA_DIR.exists()})")
print(f"Total chunks    : {total}")
if total == 0:
    raise SystemExit("\nThe database is EMPTY. Run: python -m src.ingest")

# 2. Which data sources made it in?
metas = col.get(include=["metadatas"], limit=total)["metadatas"]
print("Chunks by type  :", dict(Counter(m.get("type", "unknown") for m in metas)))

# 3. Do pages about the topic exist at all?
keyword = input("\nTopic keyword to look for in page titles (e.g. a1c): ").strip().lower()
titles = sorted({m.get("title", "") for m in metas})
matches = [t for t in titles if keyword in t.lower()]
print(f"Titles containing '{keyword}': {matches[:15] if matches else 'NONE'}")

# 4. What does a real question retrieve? (distance: lower = closer match)
question = input("\nQuestion to test: ").strip()
print("\nTop results:")
for doc, dist in store.similarity_search_with_score(question, k=4):
    print(f"- distance {dist:.3f} | {doc.metadata.get('type')} | {doc.metadata.get('title')}")
    print(f"  {doc.page_content[:150].replace(chr(10), ' ')}...")