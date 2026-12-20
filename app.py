"""
app.py  (project root)
Streamlit UI styled like a laboratory medical report.

Run from the project root:
    streamlit run app.py
"""

import html
import io
from datetime import date

import streamlit as st

from src.chain import get_chain
from src.config import model
from src.document import (
    analyze_file,
    analyze_text,
    build_doc_questions,
    from_regex,
    of_kind,
    test_results,
)
from src.parser import SUPPORTED_TYPES, extract_text, redact

MAX_QUESTIONS = 8  # keeps API usage and waiting time reasonable

st.set_page_config(page_title="Medical Report Explainer", page_icon="🩺", layout="centered")

CSS = """
<style>
.stApp { background: #e9eff4; }
.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 920px; background: #ffffff; color: #1f2a37;
    padding: 0 2.2rem 2rem 2.2rem !important; margin-top: 1.2rem;
    border: 1px solid #cfd9e2; border-radius: 6px;
    box-shadow: 0 4px 18px rgba(30, 60, 90, 0.12);
}
.letterhead {
    display: flex; justify-content: space-between; align-items: flex-end;
    background: #0b5c7a; color: #ffffff; margin: 0 -2.2rem 1.2rem -2.2rem;
    padding: 1.3rem 2.2rem; border-radius: 6px 6px 0 0; border-bottom: 5px solid #19a7a1;
}
.lab-title { font-size: 1.45rem; font-weight: 700; letter-spacing: 1.5px; }
.lab-sub { font-size: .85rem; opacity: .9; margin-top: 2px; }
.lab-meta { font-size: .78rem; text-align: right; line-height: 1.5; opacity: .95; }
.lab-meta a { color: #ffffff; text-decoration: underline; font-weight: 600; }
.lab-meta a:hover { color: #bfe9e6; }
.footer a { color: #0b5c7a; font-weight: 600; }
.notice {
    background: #fff8e6; border: 1px solid #f0d78c; border-left: 5px solid #e0a800;
    color: #5c4a00; padding: .6rem .9rem; font-size: .83rem; border-radius: 3px; margin-bottom: 1rem;
}
.sec-title {
    font-size: .82rem; font-weight: 700; letter-spacing: 2px; text-transform: uppercase;
    color: #0b5c7a; border-bottom: 2px solid #0b5c7a; padding-bottom: 4px; margin: 1.3rem 0 .8rem 0;
}
.summary { display: flex; gap: .8rem; margin-bottom: 1rem; }
.sum-box { flex: 1; border: 1px solid #d5dee6; border-radius: 4px; padding: .6rem; text-align: center; background: #f7fafc; }
.sum-num { font-size: 1.6rem; font-weight: 700; }
.sum-lbl { font-size: .72rem; letter-spacing: 1px; text-transform: uppercase; color: #52606d; }
.rpt { width: 100%; border-collapse: collapse; font-size: .92rem; margin-bottom: .5rem; }
.rpt th {
    background: #eaf1f6; color: #0b5c7a; text-align: left; font-size: .74rem;
    letter-spacing: 1px; text-transform: uppercase; padding: 8px 10px; border-bottom: 2px solid #b9c9d6;
}
.rpt td { padding: 9px 10px; border-bottom: 1px solid #e3e9ee; color: #1f2a37; }
.rpt .tname { font-weight: 600; }
.rpt .val { font-weight: 700; font-family: Consolas, monospace; }
.rpt .rng { font-family: Consolas, monospace; color: #52606d; }
.row-high { background: #fdf0f0; }
.row-low { background: #fff6e8; }
.flag { display: inline-block; padding: 2px 9px; border-radius: 3px; font-size: .72rem; font-weight: 700; letter-spacing: .6px; }
.flag-high { background: #c62828; color: #fff; }
.flag-low { background: #e67e00; color: #fff; }
.flag-normal { background: #e3f4e8; color: #1b6b35; border: 1px solid #b6dfc3; }
.flag-unknown { background: #eceff3; color: #44546a; border: 1px solid #c5d0db; }
.note-head { font-weight: 700; font-size: .95rem; padding: 4px 0 6px 10px; margin-bottom: 4px; border-left: 5px solid #0b5c7a; }
.note-high { border-left-color: #c62828; } .note-low { border-left-color: #e67e00; } .note-normal { border-left-color: #2e9e57; } .note-unknown { border-left-color: #7a8a99; }
.footer {
    margin-top: 1.5rem; padding-top: .8rem; border-top: 1px solid #cfd9e2;
    font-size: .74rem; color: #52606d; text-align: center; line-height: 1.5;
}
.stButton > button { background: #0b5c7a; color: #fff; border: 0; border-radius: 3px; font-weight: 600; }
.stButton > button:hover { background: #084760; color: #fff; }
</style>
"""


@st.cache_resource(show_spinner="Loading knowledge base...")
def load_chain():
    return get_chain()


def stream_answer(chain, question: str, topic: str = ""):
    """Yield the answer piece by piece, so st.write_stream can show it as it is written."""
    # topic = clean search term used for the fallback links
    inp = {"question": question, "topic": topic} if topic else question
    try:
        yield from chain.stream(inp)
    except Exception as e:
        yield f"Sorry, something went wrong: {e}"


def fmt_range(r) -> str:
    if r.low is not None and r.high is not None:
        return f"{r.low:g} – {r.high:g}"
    if r.high is not None:
        return f"&lt; {r.high:g}"
    if r.low is not None:
        return f"&gt; {r.low:g}"
    return "-"


def summary_html(results) -> str:
    total = len(results)
    high = sum(r.status == "high" for r in results)
    low = sum(r.status == "low" for r in results)
    unknown = sum(r.status == "unknown" for r in results)
    normal = total - high - low - unknown
    box = lambda n, label, color: (
        f"<div class='sum-box'><div class='sum-num' style='color:{color}'>{n}</div>"
        f"<div class='sum-lbl'>{label}</div></div>"
    )
    return (
        "<div class='summary'>"
        + box(total, "Tests", "#0b5c7a")
        + box(normal, "Normal", "#2e9e57")
        + box(high, "High", "#c62828")
        + box(low, "Low", "#e67e00")
        + (box(unknown, "No range", "#7a8a99") if unknown else "")
        + "</div>"
    )


def table_html(results) -> str:
    labels = {"high": "HIGH ▲", "low": "LOW ▼", "normal": "NORMAL", "unknown": "NO RANGE"}
    rows = "".join(
        f"<tr class='row-{r.status}'>"
        f"<td class='tname'>{html.escape(r.name)}</td>"
        f"<td class='val'>{r.value:g}</td>"
        f"<td>{html.escape(r.unit)}</td>"
        f"<td class='rng'>{fmt_range(r)}</td>"
        f"<td><span class='flag flag-{r.status}'>{labels[r.status]}</span></td></tr>"
        for r in results
    )
    return (
        "<table class='rpt'><thead><tr><th>Test</th><th>Result</th><th>Unit</th>"
        "<th>Reference range</th><th>Flag</th></tr></thead><tbody>" + rows + "</tbody></table>"
    )


def section(title: str):
    st.markdown(f"<div class='sec-title'>{title}</div>", unsafe_allow_html=True)


def simple_table_html(headers, rows) -> str:
    """Small report-style table. Every cell is HTML-escaped."""
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows
    )
    return f"<table class='rpt'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_document(doc, how: str, include_normal: bool, chain):
    """Show whatever was found in the document, then explain each item with the RAG chain."""
    if not doc.items:
        st.error(
            "I could not find any medical content in this document. "
            "Open the text box above to see what was read from your file."
        )
        return
    if how in ("ai", "vision"):
        st.info("This document was read with AI. Please check that the details below match your document.")

    tests = test_results(doc)
    diagnoses = of_kind(doc, "diagnosis")
    findings = of_kind(doc, "finding")
    medicines = of_kind(doc, "medicine")
    advice = of_kind(doc, "advice")

    section("Document summary")
    if doc.document_type:
        st.caption(f"Document type: {doc.document_type}")
    if diagnoses:
        chips = " ".join(f"<span class='flag flag-unknown'>{html.escape(d.name)}</span>" for d in diagnoses)
        st.markdown(f"**Diagnosis written in the document:** {chips}", unsafe_allow_html=True)
    if tests:
        st.markdown("**Test results**")
        st.markdown(summary_html(tests), unsafe_allow_html=True)
        st.markdown(table_html(tests), unsafe_allow_html=True)
    if findings:
        st.markdown("**Findings**")
        st.markdown(
            simple_table_html(["Item", "As written"], [(f.name, f.value) for f in findings]),
            unsafe_allow_html=True,
        )
    if medicines:
        st.markdown("**Medicines (exactly as written)**")
        st.markdown(
            simple_table_html(["Medicine", "Instructions"], [(m.name, m.note) for m in medicines]),
            unsafe_allow_html=True,
        )
        st.caption("Take medicines only as your doctor prescribed. This app never changes a prescription.")
    if advice:
        st.markdown("**Advice / follow-up**")
        for item in advice:
            st.markdown(f"- {item.name} {item.value}".strip())

    all_items = build_doc_questions(doc, include_normal=include_normal, limit=1000)
    if not all_items:
        st.success("All results are within the ranges printed on the document.")
        return
    if len(all_items) > MAX_QUESTIONS:
        st.info(f"Showing the first {MAX_QUESTIONS} of {len(all_items)} items.")

    section("Interpretation notes")
    for it in all_items[:MAX_QUESTIONS]:
        with st.container(border=True):
            st.markdown(
                f"<div class='note-head note-{it['status']}'>{html.escape(it['label'])}</div>",
                unsafe_allow_html=True,
            )
            st.write_stream(stream_answer(chain, it["question"], topic=it["topic"]))


# ---------- Letterhead ----------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    f"""<div class='letterhead'>
<div><div class='lab-title'>🩺 MEDICAL REPORT EXPLAINER</div>
<div class='lab-sub'>Laboratory results in plain language</div></div>
<div class='lab-meta'>Date: {date.today().strftime('%d %b %Y')}<br>Knowledge source: <a href='https://medlineplus.gov' target='_blank' rel='noopener noreferrer'>MedlinePlus.gov</a></div>
</div>""",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='notice'><b>Educational use only.</b> This is not medical advice and cannot "
    "diagnose anything. Please talk to a doctor about your results. Do not upload personal "
    "details such as your name or phone number.</div>",
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner="Building the knowledge base (first start only)...")
def ensure_database() -> str:
    """On a fresh deployment (for example Streamlit Cloud) the vector DB does not exist yet: build it once."""
    from src.vec_store import get_vector_store

    if get_vector_store()._collection.count() > 0:
        return ""
    from src.ingest import main as build_database

    try:
        build_database()
        return ""
    except SystemExit as e:  # ingest stops with a message when no data files are found
        return str(e)


db_error = ensure_database()
if db_error:
    st.error(f"The knowledge base is empty. {db_error}")

chain = load_chain()
MIME_BY_EXT = {"pdf": "application/pdf", "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg"}

tab_doc, tab_ask = st.tabs(["📄 Explain my document", "💬 Ask a question"])

# ---------- Tab 1: explain any medical document ----------
with tab_doc:
    section("Document input")
    st.caption(
        "Lab reports, doctor's notes, prescriptions, discharge summaries and more. "
        "Accepted: PDF, DOCX, TXT, MD, CSV, JSON, XLSX, HTML and images (PNG, JPG)."
    )
    uploaded = st.file_uploader("Upload your document", type=SUPPORTED_TYPES)
    pasted = st.text_area("...or paste the text", height=140)
    include_normal = st.checkbox("Also explain normal test results", value=False)
    use_ai = st.checkbox(
        "Use AI to understand the document (names, phone numbers, IDs and addresses are removed "
        "from the text before it is sent to Gemini)",
        value=True,
    )
    use_vision = st.checkbox(
        "Also let AI read scanned PDFs and images (the WHOLE file, including any personal "
        "details, is sent to Gemini)",
        value=False,
    )

    if st.button("Explain my document", key="doc_btn"):
        data = uploaded.getvalue() if uploaded is not None else None
        ext = uploaded.name.rsplit(".", 1)[-1].lower() if uploaded is not None else ""

        # 1. get the text
        text = ""
        if uploaded is not None:
            try:
                text = extract_text(io.BytesIO(data), uploaded.name)
            except Exception as e:
                st.error(f"Could not read this file: {e}")
        elif pasted.strip():
            text = pasted

        # 2. understand it
        doc, how = None, ""
        if text.strip():
            if use_ai:
                with st.spinner("Reading your document..."):
                    try:
                        doc, how = analyze_text(text, model), "ai"
                    except Exception as e:
                        st.warning(f"AI reading failed ({e}). Trying the basic reader instead.")
            if doc is None or not doc.items:
                doc, how = from_regex(text), "basic"
            with st.expander("Text read from your file" + (" (personal details removed)" if use_ai else "")):
                st.text((redact(text) if use_ai else text)[:3000])
        elif data is not None and ext in MIME_BY_EXT:
            if use_vision:
                with st.spinner("Reading the scanned file with AI..."):
                    try:
                        doc, how = analyze_file(data, MIME_BY_EXT[ext], model), "vision"
                    except Exception as e:
                        st.error(str(e))
            else:
                st.warning(
                    "No readable text was found. This looks like a scanned document or an image. "
                    "Tick 'Also let AI read scanned PDFs and images' to try reading it with AI."
                )
        elif uploaded is not None:
            st.warning("No text was found in this file.")
        else:
            st.info("Please upload a file or paste some text first.")

        # 3. show and explain
        if doc is not None:
            render_document(doc, how, include_normal, chain)

# ---------- Tab 2: ask a question ----------
with tab_ask:
    section("Clinical Q&A")
    question = st.text_input(
        "Your question", placeholder="What does a high LDL cholesterol result mean?"
    )
    if st.button("Get answer", key="ask_btn") and question.strip():
        with st.container(border=True):
            st.markdown(
                "<div class='note-head'>Answer</div>", unsafe_allow_html=True
            )
            st.write_stream(stream_answer(chain, question.strip()))

# ---------- Footer ----------
st.markdown(
    "<div class='footer'>Information from <a href='https://medlineplus.gov' target='_blank' rel='noopener noreferrer'>MedlinePlus.gov</a>, U.S. National Library of Medicine. "
    "Reference ranges differ between laboratories: always compare with the range printed on "
    "your own report.<br>This tool does not provide medical advice, diagnosis or treatment.</div>",
    unsafe_allow_html=True,
)