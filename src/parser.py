"""
src/report_parser.py
Reads the TEXT of a lab report, finds each test (name, value, unit, reference
range), marks it low / high / normal, and builds one question per result for
the RAG chain.

Works best on text reports and text-based PDFs. Scanned images need OCR
(not included).

Test it from the project root:
    python -m src.report_parser
"""

import re
from dataclasses import dataclass
from typing import Optional

from langsmith import traceable

# name  value  rest-of-line   (value may be glued to its unit, e.g. "10.2g/dL")
LINE_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z][A-Za-z0-9 ()/,.%+\-']*?)\s+"
    r"(?P<value>\d+(?:\.\d+)?)(?:\s+|(?=[A-Za-z%µ]))(?P<rest>.+?)\s*$"
)

# "12.0 - 15.5"  or  "12.0 to 15.5"  or  "< 100"  or  "> 40"
RANGE_RE = re.compile(
    r"(?P<lo>\d+(?:\.\d+)?)\s*(?:-|to)\s*(?P<hi>\d+(?:\.\d+)?)"
    r"|(?P<op><=|>=|<|>|≤|≥)\s*(?P<lim>\d+(?:\.\d+)?)"
)

_LESS = re.compile(r"\b(?:less than|up ?to|below|under)\b", re.I)
_MORE = re.compile(r"\b(?:greater than|more than|above|over)\b", re.I)
_FLAG = r"(?:HH|LL|H|L|(?i:high|low|abnormal|normal))"
_LABEL = re.compile(
    r"(?i)\b(?:ref(?:erence)?(?:\s*range|\s*interval)?|normal|range|optimal|desirable|biological)\b\s*:?\s*$"
)
# words that start non-test lines (used only by the no-range fallback)
_SKIP_NAMES = ("page", "date", "age", "phone", "mobile", "tel", "fax", "id", "no", "sample",
               "collected", "reported", "patient", "visit", "bill", "year", "pin", "ref")


@dataclass
class TestResult:
    name: str
    value: float
    unit: str
    low: Optional[float]
    high: Optional[float]
    status: str  # "low", "high", "normal", or "unknown" (no reference range found)

    def to_question(self) -> str:
        unit = f" {self.unit}" if self.unit else ""
        if self.status == "unknown":
            return f"What does the {self.name} test measure, and what can high or low results mean?"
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


def _clean_line(line: str) -> str:
    """Make different report layouts look alike before matching."""
    line = line.replace("\t", "  ").replace("|", "  ").replace("*", " ")
    line = re.sub(r"[—–−]", "-", line)
    line = re.sub(r"(?<=\d),(?=\d{3}\b)", "", line)  # 4,500 -> 4500
    line = re.sub(r"^(\s*[A-Za-z][^:]{0,60}?):\s*", r"\1  ", line)  # "Hemoglobin: 10.2"
    line = _LESS.sub("<", line)
    line = _MORE.sub(">", line)
    return line


@traceable(name="parse_report")
def parse_report(text: str, allow_no_range: bool = False) -> list[TestResult]:
    """Return one TestResult per test line.

    By default a line needs a value AND a reference range. With
    allow_no_range=True, lines that have only a value and a unit are also
    returned with status "unknown" (used as a fallback).
    """
    results = []
    for raw in text.splitlines():
        m = LINE_RE.match(_clean_line(raw))
        if not m:
            continue

        rest = m.group("rest")
        rest = re.sub(rf"^{_FLAG}\b[\s:]*", "", rest)  # flag right after the value
        rest = re.sub(rf"\s+{_FLAG}\s*$", "", rest)  # flag at end of line
        name = m.group("name").strip()
        value = float(m.group("value"))

        r = RANGE_RE.search(rest)
        if r:
            unit = rest[: r.start()].strip()
            unit = _LABEL.sub("", unit).rstrip("([ :").strip()
            low = high = None
            if r.group("lo"):
                low, high = float(r.group("lo")), float(r.group("hi"))
            else:
                limit = float(r.group("lim"))
                if r.group("op") in ("<", "<=", "≤"):
                    high = limit  # "< 100" means upper limit
                else:
                    low = limit  # "> 40" means lower limit
            status = _status(value, low, high)
        elif allow_no_range:
            unit = rest.strip()
            looks_like_unit = re.fullmatch(r"[A-Za-z%µ][A-Za-z0-9%µ^/.\-]{0,14}", unit)
            if not looks_like_unit or name.lower().split()[0] in _SKIP_NAMES:
                continue
            low = high = None
            status = "unknown"
        else:
            continue

        results.append(TestResult(name, value, unit, low, high, status))
    return results


def build_questions(results: list[TestResult], only_abnormal: bool = True) -> list[str]:
    chosen = [r for r in results if r.status != "normal"] if only_abnormal else results
    return [r.to_question() for r in chosen]


def extract_text_from_pdf(file) -> str:
    """Read text from a text-based PDF. Needs: pip install pdfplumber"""
    import pdfplumber

    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def extract_text_from_docx(file) -> str:
    """Read a Word (.docx) file, including tables. Needs: pip install python-docx"""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(file)
    lines = []
    # walk the body in order so paragraphs and tables stay in the right sequence
    for child in doc.element.body.iterchildren():
        if child.tag.endswith("}p"):
            lines.append(Paragraph(child, doc).text)
        elif child.tag.endswith("}tbl"):
            for row in Table(child, doc).rows:
                cells = []
                for cell in row.cells:
                    t = " ".join(cell.text.split())
                    if t and (not cells or cells[-1] != t):  # merged cells repeat
                        cells.append(t)
                lines.append("   ".join(cells))
    return "\n".join(lines)


def _read_text(file) -> str:
    """Read a text-like file object (bytes or str) into a string."""
    data = file.read()
    return data.decode("utf-8-sig", errors="ignore") if isinstance(data, bytes) else data


# ---------- CSV / JSON support ----------
# Column / key names we accept (case-insensitive; spaces and dashes become "_")
NAME_KEYS = ("test", "test_name", "name", "parameter", "investigation", "analyte", "component")
VALUE_KEYS = ("result", "value", "observed", "observed_value")
UNIT_KEYS = ("unit", "units")
RANGE_KEYS = ("reference_range", "ref_range", "range", "normal_range", "reference", "normal", "ref")
LOW_KEYS = ("low", "min", "ref_low", "lower", "range_low", "reference_low")
HIGH_KEYS = ("high", "max", "ref_high", "upper", "range_high", "reference_high")


def _norm_key(k) -> str:
    return re.sub(r"[\s\-]+", "_", str(k).strip().lower())


def _pick(rec: dict, keys) -> str:
    for k in keys:
        v = rec.get(k)
        if v is not None and str(v).strip() != "":
            return str(v).strip()
    return ""


def _record_to_line(rec: dict) -> Optional[str]:
    """Turn one {test, result, unit, range} record into a line the parser understands."""
    rec = {_norm_key(k): v for k, v in rec.items()}
    name, value = _pick(rec, NAME_KEYS), _pick(rec, VALUE_KEYS)
    if not name or not value:
        return None
    unit = _pick(rec, UNIT_KEYS)
    rng = _pick(rec, RANGE_KEYS)
    if not rng:
        lo, hi = _pick(rec, LOW_KEYS), _pick(rec, HIGH_KEYS)
        if lo and hi:
            rng = f"{lo} - {hi}"
        elif hi:
            rng = f"< {hi}"
        elif lo:
            rng = f"> {lo}"
    return f"{name}   {value}   {unit}   {rng}".replace("      ", "   ")


def extract_text_from_csv(file) -> str:
    """CSV with a header row such as: Test,Result,Unit,Reference Range"""
    import csv
    import io

    text = _read_text(file)
    try:
        dialect = csv.Sniffer().sniff(text[:2000], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(text), dialect=dialect)
    lines = []
    for row in reader:
        line = _record_to_line({k: v for k, v in row.items() if k})
        if line:
            lines.append(line)
    if not lines:  # no usable header: treat each row as plain text cells
        rows = csv.reader(io.StringIO(text), dialect=dialect)
        lines = ["   ".join(c.strip() for c in r if c.strip()) for r in rows]
    return "\n".join(lines)


def _find_records(obj) -> list:
    """Find the list of test records inside any reasonable JSON layout."""
    if isinstance(obj, list):
        if obj and all(isinstance(x, dict) for x in obj):
            return obj
        return [r for x in obj for r in _find_records(x)]
    if isinstance(obj, dict):
        if any(_norm_key(k) in NAME_KEYS for k in obj):
            return [obj]
        # {"Hemoglobin": {"value": 10.2, ...}, ...}  -> the key is the test name
        if obj and all(isinstance(v, dict) for v in obj.values()):
            return [{"name": k, **v} for k, v in obj.items()]
        return [r for v in obj.values() for r in _find_records(v)]
    return []


def extract_text_from_json(file) -> str:
    """JSON list of tests, or an object that contains one (e.g. {"results": [...]})."""
    import json

    data = json.loads(_read_text(file))
    lines = [_record_to_line(r) for r in _find_records(data)]
    return "\n".join(l for l in lines if l)


SUPPORTED_TYPES = ["pdf", "docx", "txt", "csv", "json"]


def extract_text(file, filename: str) -> str:
    """Pick the right reader from the file extension."""
    name = filename.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(file)
    if name.endswith(".docx"):
        return extract_text_from_docx(file)
    if name.endswith(".csv"):
        return extract_text_from_csv(file)
    if name.endswith(".json"):
        return extract_text_from_json(file)
    if name.endswith(".txt"):
        return _read_text(file)
    raise ValueError("Unsupported file type. Please upload .pdf, .docx, .txt, .csv or .json")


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