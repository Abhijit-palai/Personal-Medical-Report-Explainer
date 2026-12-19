"""
src/chain.py
RAG chain: question -> retrieve chunks -> fill prompt -> LLM -> text answer.
LangSmith traces every step automatically (set LANGSMITH_* in .env).

If the knowledge base cannot answer, the prompt tells the model to share the
"fallback links" built here. The links are created in code (not by the LLM),
so the model never has to invent a URL.

Test it from the project root:
    python -m src.chain
"""

import re
from urllib.parse import quote_plus

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from src.config import model
from src.prompts import prompt
from src.retriever import get_retriever

# MedlinePlus's own site-search address (the same one its search box uses)
MEDLINEPLUS_SEARCH = "https://vsearch.nlm.nih.gov/vivisimo/cgi-bin/query-meta?v%3Aproject=medlineplus&query="
MEDLINEPLUS_TOPICS_AZ = "https://medlineplus.gov/healthtopics.html"


def format_docs(docs) -> str:
    """Turn retrieved chunks into one text block, with the source on each chunk."""
    return "\n\n".join(
        f"[Source: {d.metadata.get('title')} | {d.metadata.get('url')}]\n{d.page_content}"
        for d in docs
    )


def search_term(question: str) -> str:
    """Shorten a question to its keywords, e.g. 'What is ovulation in women?' -> 'ovulation in women'."""
    term = question.strip().lower()
    term = re.sub(r"\([^)]*\)", "", term)  # drop "(165 mg/dL)"
    term = re.sub(r"^(what|how|why|when|who|which)\b(\s+(is|are|does|do|can|to))?(\s+(the|a|an))?\s+", "", term)
    term = term.strip(" ?.!")
    term = re.sub(r"\s+(mean|means)$", "", term)  # "... result mean" -> "... result"
    term = re.sub(r"\s+", " ", term)  # collapse double spaces
    return term or question.strip()


def build_fallback_links(question: str) -> str:
    """Trusted links to show when the knowledge base has no answer."""
    term = search_term(question)
    return (
        f"- Search MedlinePlus for '{term}': {MEDLINEPLUS_SEARCH}{quote_plus(term)}\n"
        f"- MedlinePlus A-Z list of health topics: {MEDLINEPLUS_TOPICS_AZ}"
    )


def get_chain():
    retriever = get_retriever()  # build once, reuse for every question
    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
            "fallback_links": RunnableLambda(build_fallback_links),
        }
        | prompt
        | model
        | StrOutputParser()
    )


if __name__ == "__main__":
    chain = get_chain()
    question = input("Enter your question: ")
    print("\n" + chain.invoke(question))