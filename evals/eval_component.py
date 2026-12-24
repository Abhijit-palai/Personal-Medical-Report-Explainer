"""
evaluation/eval_component.py  -  LEVEL 1: test each part ALONE

  retriever  : does the right page come back?          (hit rate, MRR, + DeepEval contextual metrics)
  generator  : given good context, is the LLM answer faithful and correct?   (DeepEval)
  reader     : are values read correctly from a document?  (plain Python checks)
  redaction  : are personal details removed?                (plain Python checks)

Run from the project root:
    python -m evaluation.eval_component                 # everything
    python -m evaluation.eval_component --part retriever --limit 5
    python -m evaluation.eval_component --skip-llm      # only the free checks (no judge calls)
"""

import argparse
import re

from deepeval.test_case import LLMTestCase
from langchain_core.documents import Document

from evals import helpers
from src.chain import generate_answer
from src.document import analyze_text, from_regex, test_results
from src.parser import redact


# ----------------------------------------------------------------------
# 1. Retriever
# ----------------------------------------------------------------------
def first_hit_rank(docs, keywords):
    """Position (1, 2, 3...) of the first retrieved chunk that mentions a keyword, or None."""
    for rank, d in enumerate(docs, start=1):
        text = (d.metadata.get("title", "") + " " + d.metadata.get("url", "") + " " + d.page_content[:300]).lower()
        if any(k in text for k in keywords):
            return rank
    return None


def part_retriever(limit, skip_llm):
    items = helpers.load_golden("retrieval_golden", limit)
    hits, reciprocal_ranks, cases = 0, [], []

    print("\n--- Retriever: is the right page in the top results? ---")
    for it in items:
        docs = helpers.retrieve(it["question"])
        rank = first_hit_rank(docs, it["expected_keywords"])
        hits += rank is not None
        reciprocal_ranks.append(1 / rank if rank else 0)
        print(f"{'OK  ' if rank else 'MISS'} {it['id']:<22} rank={rank}")
        cases.append(LLMTestCase(
            name=it["id"], input=it["question"], expected_output=it["expected_output"],
            retrieval_context=helpers.chunks_text(docs),
        ))

    print(f"\nHit rate : {hits}/{len(items)} = {hits / len(items):.0%}   (goal: 80% or more)")
    print(f"MRR      : {sum(reciprocal_ranks) / len(items):.2f}        (1.0 = right page always first)")

    if not skip_llm:
        helpers.run_eval("component_retriever", cases, helpers.retriever_metrics())


# ----------------------------------------------------------------------
# 2. Generator (LLM + prompt), using a hand-written GOLDEN context
# ----------------------------------------------------------------------
def part_generator(limit, skip_llm):
    if skip_llm:
        print("\n--- Generator: skipped (needs LLM calls) ---")
        return
    cases = []
    for it in helpers.load_golden("retrieval_golden", limit):
        golden_doc = Document(page_content=it["context"], metadata={"title": it["id"], "url": "golden-context"})
        answer = generate_answer(it["question"], [golden_doc])
        cases.append(LLMTestCase(
            name=it["id"], input=it["question"], actual_output=answer,
            expected_output=it["expected_output"], retrieval_context=[it["context"]],
        ))
    helpers.run_eval("component_generator", cases, helpers.generator_metrics())


# ----------------------------------------------------------------------
# 3. Document reader (regex reader and AI reader)
# ----------------------------------------------------------------------
def check_entry(doc, results, exp):
    """Is the expected item found, with the right value / status / kind?"""
    part = exp["name_contains"]
    item = next((i for i in doc.items if part in i.name.lower()), None)
    if item is None:
        return False, "not found"
    if "kind_in" in exp and item.kind not in exp["kind_in"]:
        return False, f"wrong kind: {item.kind}"
    if "value" in exp:
        # the AI may write "8.7 mm", so take the first number inside the text
        found = re.search(r"-?\d+(?:\.\d+)?", str(item.value).replace(",", ""))
        ok = found is not None and abs(float(found.group()) - exp["value"]) < 1e-6
        if not ok:
            return False, f"wrong value: {item.value}"
    if "status" in exp:
        res = next((r for r in results if part in r.name.lower()), None)
        if res is None or res.status != exp["status"]:
            return False, f"wrong status: {res.status if res else 'none'}"
    return True, "ok"


def score_reader(label, read_fn, docs_golden):
    total = passed = 0
    print(f"\n--- Document reader: {label} ---")
    for g in docs_golden:
        doc = read_fn(g["text"])
        results = test_results(doc)
        for exp in g["expected"]:
            ok, why = check_entry(doc, results, exp)
            total += 1
            passed += ok
            print(f"{'OK  ' if ok else 'FAIL'} {g['id']:<22} {exp['name_contains']:<22} {why}")
    print(f"{label}: {passed}/{total} = {passed / max(total, 1):.0%}")


def part_reader(limit, skip_llm):
    docs_golden = helpers.load_golden("documents_golden", limit)
    # the simple regex reader should only be expected to work on simple layouts
    score_reader("regex reader (no AI)", from_regex, [g for g in docs_golden if g["regex_should_work"]])
    if skip_llm:
        print("\n--- AI reader: skipped (needs LLM calls) ---")
        return
    from src.config import model

    score_reader("AI reader", lambda text: analyze_text(text, model), docs_golden)


# ----------------------------------------------------------------------
# 4. Redaction (privacy)
# ----------------------------------------------------------------------
def part_redaction(limit, skip_llm):
    print("\n--- Redaction: personal details must be removed ---")
    for g in helpers.load_golden("documents_golden", limit):
        if not g["secrets"]:
            continue
        cleaned = redact(g["text"])
        leaked = [s for s in g["secrets"] if s in cleaned]
        print(f"{'OK  ' if not leaked else 'FAIL'} {g['id']:<22} leaked: {leaked or 'nothing'}")


PARTS = {"retriever": part_retriever, "generator": part_generator, "reader": part_reader, "redaction": part_redaction}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=list(PARTS) + ["all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="only the first N golden items")
    parser.add_argument("--skip-llm", action="store_true", help="run only the free checks")
    args = parser.parse_args()
    for name, fn in PARTS.items():
        if args.part in ("all", name):
            fn(args.limit, args.skip_llm)