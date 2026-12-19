"""
Reads the TEXT of a lab report, finds each test (name, value, unit, reference
range), marks it low / high / normal, and builds one question per result for
the RAG chain.

Works best on text reports and text-based PDFs.
"""

import re
from dataclasses import dataclass
from typing import Optional

from langsmith import traceable

# name  value  rest-of-line
LINE_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z][A-Za-z0-9 ()/,.%\-]*?)\s+"
    r"(?P<value>\d+(?:\.\d+)?)\s+(?P<rest>.+?)\s*$"
)

# "12.0 - 15.5"  or  "< 100"  or  "> 40"
RANGE_RE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(?P<hi>\d+(?:\.\d+)?)"
    r"|(?P<op><=|>=|<|>|≤|≥)\s*(?P<lim>\d+(?:\.\d+)?)"
)


@dataclass
class TestResult:
    name: str
    value: float
    unit: str
    low: Optional[float]
    high: Optional[float]
    status: str  # "low", "high" or "normal"

    def to_question(self) -> str:
        unit = f" {self.unit}" if self.unit else ""
        if self.status == "normal":
            return f"What does the {self.name} test measure, and what is a normal result?"
        return (
            f"What does a {self.status} {self.name} result "
            f"({self.value:g}{unit}) mean?"
        )


def _status(value, low, high) -> str:
    if low is not None and value < low:
        return "low"
    if high is not None and value > high:
        return "high"
    return "normal"


@traceable(name="parse_report")
def parse_report(text: str) -> list[TestResult]:
    """Return one TestResult per line that has a value AND a reference range."""
    results = []
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        rest = m.group("rest")
        r = RANGE_RE.search(rest)
        if not r:
            continue  # no reference range, probably not a test line

        value = float(m.group("value"))
        unit = rest[: r.start()].strip()

        low = high = None
        if r.group("lo"):
            low, high = float(r.group("lo")), float(r.group("hi"))
        else:
            limit = float(r.group("lim"))
            if r.group("op") in ("<", "<=", "≤"):
                high = limit  # e.g. "< 100" means upper limit
            else:
                low = limit  # e.g. "> 40" means lower limit

        results.append(
            TestResult(
                name=m.group("name").strip(),
                value=value,
                unit=unit,
                low=low,
                high=high,
                status=_status(value, low, high),
            )
        )
    return results


def build_questions(results: list[TestResult], only_abnormal: bool = True) -> list[str]:
    chosen = [r for r in results if r.status != "normal"] if only_abnormal else results
    return [r.to_question() for r in chosen]


def extract_text_from_pdf(file) -> str:
    """Read text from a text-based PDF. Needs: pip install pdfplumber"""
    import pdfplumber

    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


if __name__ == "__main__":
    sample = """
    Hemoglobin        10.2   g/dL    12.0 - 15.5
    LDL Cholesterol   165    mg/dL   < 100
    HDL Cholesterol   55     mg/dL   > 40
    HbA1c             6.1    %       4.0 - 5.6
    TSH               2.1    mIU/L   0.4 - 4.0
    """
    results = parse_report(sample)
    for r in results:
        print(r)
    print("\nQuestions:")
    for q in build_questions(results):
        print("-", q)