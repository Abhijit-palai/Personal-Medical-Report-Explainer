"""

RAG chain: question -> retrieve chunks -> fill prompt -> LLM -> text answer.
LangSmith traces every step automatically (set LANGSMITH_* in .env).

If the knowledge base cannot answer, the prompt tells the model to share the
"fallback links" built here. The links are created in code (not by the LLM),
so the model never has to invent a URL.

"""

import re
from operator import itemgetter
from urllib.parse import quote_plus

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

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


def clean_topic(text: str) -> str:
    """'Endometrial Thickness (ET)' -> 'endometrial thickness'."""
    text = re.sub(r"\([^)]*\)", "", text.lower())
    return re.sub(r"\s+", " ", text).strip(" ?.!,")


def search_term(question: str) -> str:
    """Shorten a question to its keywords, e.g. 'What is ovulation in women?' -> 'ovulation in women'."""
    term = clean_topic(question)
    term = re.sub(r"^(what|how|why|when|who|which)\b(\s+(is|are|does|do|can|to))?(\s+(the|a|an))?\s+", "", term)
    term = re.sub(r"\s+(mean|means)$", "", term)  # "... result mean" -> "... result"
    return term or question.strip()


def build_fallback_links(term: str) -> str:
    """Trusted links to show when the knowledge base has no answer."""
    return (
        f"- Search MedlinePlus for '{term}': {MEDLINEPLUS_SEARCH}{quote_plus(term)}\n"
        f"- MedlinePlus A-Z list of health topics: {MEDLINEPLUS_TOPICS_AZ}"
    )


def _normalize_input(inp) -> dict:
    """Accept a plain question string or a {"question", "topic"} dict."""
    if isinstance(inp, dict):
        question = inp["question"]
        topic = clean_topic(inp["topic"]) if inp.get("topic") else search_term(question)
    else:
        question, topic = inp, search_term(inp)
    return {"question": question, "topic": topic}


def get_chain():
    retriever = get_retriever()  # build once, reuse for every question
    return (
        RunnableLambda(_normalize_input)
        | {
            "context": itemgetter("question") | retriever | format_docs,
            "question": itemgetter("question"),
            "fallback_links": itemgetter("topic") | RunnableLambda(build_fallback_links),
        }
        | prompt
        | model
        | StrOutputParser()
    )

def generate_answer(question: str, docs: list, topic: str = "") -> str:
    """Write an answer from chunks you ALREADY have (the evaluation scripts use this).

    get_chain() does retrieve + answer in one go. Evaluation needs the two steps
    apart: it tests the retriever alone, then the answer step alone.
    """
    term = clean_topic(topic) if topic else search_term(question)
    answer_chain = prompt | model | StrOutputParser()
    return answer_chain.invoke({
        "context": format_docs(docs),
        "question": question,
        "fallback_links": build_fallback_links(term),
    })

if __name__ == "__main__":
    chain = get_chain()
    question = input("Enter your question: ")
    print("\n" + chain.invoke(question))