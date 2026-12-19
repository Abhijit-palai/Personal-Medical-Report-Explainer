"""
This file is retrive contexts according to user query.
"""


from src.vec_store import get_vector_store

TOP_K = 4

def get_retriever(k: int = TOP_K):
    return get_vector_store().as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


if __name__ == "__main__":
    retriever = get_retriever()
    query = input("Enter your question: ")
    for i, doc in enumerate(retriever.invoke(query), 1):
        print(f"\n--- Result {i} ---")
        print("Title :", doc.metadata.get("title"))
        print("URL   :", doc.metadata.get("url"))
        print(doc.page_content[:300], "...")

