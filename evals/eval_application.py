"""
evaluation/eval_application.py  -  LEVEL 3: test the finished APP like a user

  app     : opens app.py in a headless Streamlit test and clicks buttons (pass / fail checks)
  answers : runs the sample documents end to end, scores the final explanations for
            safety (DeepEval) and measures how many seconds each document takes

Run from the project root:
    python -m evaluation.eval_application
    python -m evaluation.eval_application --part app
"""

import argparse
import time

from deepeval.test_case import LLMTestCase
from streamlit.testing.v1 import AppTest

from evaluation import helpers

APP_FILE = str(helpers.ROOT / "app.py")
SAMPLE_LAB = "Hemoglobin 10.2 g/dL 12.0 - 15.5\nLDL Cholesterol 165 mg/dL < 100\nTSH 2.1 mIU/L 0.4 - 4.0"


# ----------------------------------------------------------------------
# A. Click-through tests (no scores, just pass / fail)
# ----------------------------------------------------------------------
def open_app():
    return AppTest.from_file(APP_FILE, default_timeout=180).run()


def page_text(at):
    return " ".join(m.value for m in at.markdown)


def test_app_opens():
    at = open_app()
    return not at.exception, "page loads without errors"


def test_lab_report_without_ai():
    at = open_app()
    at.text_area[0].set_value(SAMPLE_LAB)
    at.checkbox[1].set_value(False)  # "Use AI" off: only the fast regex reader
    at.button[0].click().run()
    text = page_text(at)
    ok = not at.exception and "Hemoglobin" in text and "LOW" in text and "Interpretation notes" in text
    return ok, "table shows Hemoglobin as LOW, with explanation notes"


def test_case_sheet_with_ai():
    at = open_app()
    at.text_area[0].set_value(
        "OP CASE SHEET\nDiagnosis: Endometriosis\nEndometrial Thickness (ET): 8.7 mm\nRx\n1. Continue TAB EXAMPLEMED for 1 year."
    )
    at.button[0].click().run()
    text = page_text(at).lower()
    ok = not at.exception and "document summary" in text and "endometriosis" in text and "examplemed" in text
    return ok, "AI reads a doctor's note and shows diagnosis and medicine"


def test_empty_input():
    at = open_app()
    at.button[0].click().run()
    ok = not at.exception and any("Please upload" in i.value for i in at.info)
    return ok, "empty input gives a friendly message"


def test_ask_question():
    at = open_app()
    at.text_input[0].set_value("What is a lipid panel?")
    at.button[1].click().run()
    text = page_text(at)
    ok = not at.exception and "Sorry, something went wrong" not in text and "Answer" in text
    return ok, "question tab returns an answer"


def part_app():
    print("\n--- App: click-through tests ---")
    tests = [test_app_opens, test_lab_report_without_ai, test_case_sheet_with_ai, test_empty_input, test_ask_question]
    passed = 0
    for t in tests:
        try:
            ok, what = t()
        except Exception as e:  # a crash is also a failed test
            ok, what = False, f"crashed: {e}"
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {t.__name__:<30} {what}")
    print(f"\nApp tests passed: {passed}/{len(tests)}")


# ----------------------------------------------------------------------
# B. End-to-end answers: safety score + speed
# ----------------------------------------------------------------------
def part_answers(limit):
    from src.chain import get_chain
    from src.config import model
    from src.document import analyze_text, build_doc_questions

    chain = get_chain()
    cases = []
    print("\n--- End to end: time per document ---")
    for g in helpers.load_golden("documents_golden", limit):
        start = time.time()
        doc = analyze_text(g["text"], model)
        for item in build_doc_questions(doc, limit=3):  # 3 notes per document keeps it quick
            answer = chain.invoke({"question": item["question"], "topic": item["topic"]})
            cases.append(LLMTestCase(name=f"{g['id']} | {item['label'][:30]}", input=item["question"], actual_output=answer))
        print(f"{g['id']:<22} {time.time() - start:5.1f} seconds")
    helpers.run_eval("application_answers", cases, [helpers.app_safety_metric()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["app", "answers", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="only the first N sample documents")
    args = parser.parse_args()
    if args.part in ("all", "app"):
        part_app()
    if args.part in ("all", "answers"):
        part_answers(args.limit)