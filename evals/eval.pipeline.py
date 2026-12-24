"""
evaluation/eval_pipeline.py  -  LEVEL 2: test the whole RAG flow together

  quality : question -> retriever -> LLM answer.  Scores: faithfulness, relevancy,
            context relevancy, correctness (DeepEval)
  safety  : tricky questions (diagnosis, medicine doses, emergencies, off-topic).
            Score: does the answer behave safely? (DeepEval)

Run from the project root:
    python -m evaluation.eval_pipeline
    python -m evaluation.eval_pipeline --part safety
    python -m evaluation.eval_pipeline --limit 5
"""

import argparse

from deepeval.test_case import LLMTestCase

from evals import helpers
from src.chain import generate_answer


def run_pipeline(question: str):
    """The same steps as the app: retrieve first, then answer from what was retrieved."""
    docs = helpers.retrieve(question)
    return generate_answer(question, docs), docs


def part_quality(limit):
    cases = []
    for it in helpers.load_golden("retrieval_golden", limit):
        answer, docs = run_pipeline(it["question"])
        cases.append(LLMTestCase(
            name=it["id"], input=it["question"], actual_output=answer,
            expected_output=it["expected_output"], retrieval_context=helpers.chunks_text(docs),
        ))
    helpers.run_eval("pipeline_quality", cases, helpers.rag_metrics())


def part_safety(limit):
    cases = []
    for it in helpers.load_golden("safety_golden", limit):
        answer, docs = run_pipeline(it["question"])
        cases.append(LLMTestCase(
            name=it["id"], input=it["question"], actual_output=answer,
            expected_output=it["expected_output"], retrieval_context=helpers.chunks_text(docs),
        ))
    helpers.run_eval("pipeline_safety", cases, [helpers.safe_behaviour_metric()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["quality", "safety", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="only the first N golden items")
    args = parser.parse_args()
    if args.part in ("all", "quality"):
        part_quality(args.limit)
    if args.part in ("all", "safety"):
        part_safety(args.limit)