"""
RAG chain: question -> retrieve chunks -> fill prompt -> LLM -> text answer.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from src.config import model
from src.prompts import prompt
from src.retriever import get_retriever


def format_docs(docs) -> str:
    """Turn retrieved chunks into one text block, with the source on each chunk."""
    return "\n\n".join(
        f"[Source: {d.metadata.get('title')} | {d.metadata.get('url')}]\n{d.page_content}"
        for d in docs
    )


def get_chain():
    retriever = get_retriever()  # build once, reuse for every question
    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt | model | StrOutputParser()
    )


if __name__ == "__main__":
    chain = get_chain()
    question = input("Enter your question: ")
    print("\n" + chain.invoke(question))