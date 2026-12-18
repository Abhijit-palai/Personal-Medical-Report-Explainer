"""
This file is retrive contexts according to user query.
"""

from src.vec_store import get_vector_store


def get_retriever(k: int = 4):
    return get_vector_store().as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )





