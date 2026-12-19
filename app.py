"""
app.py  (project root)
Streamlit UI styled like a laboratory medical report.

Run from the project root:
    streamlit run app.py
"""

import html
from datetime import date

import streamlit as st

from src.chain import get_chain
from src.parser import SUPPORTED_TYPES, extract_text, parse_report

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


def ask(chain, question: str) -> str:
    try:
        return chain.invoke(question)
    except Exception as e:
        return f"Sorry, something went wrong: {e}"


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


# ---------- Letterhead ----------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    f"""<div class='letterhead'>
<div><div class='lab-title'>🩺 MEDICAL REPORT EXPLAINER</div>
<div class='lab-sub'>Laboratory results in plain language</div></div>
<div class='lab-meta'>Date: {date.today().strftime('%d %b %Y')}<br>Knowledge source: MedlinePlus.gov</div>
</div>""",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='notice'><b>Educational use only.</b> This is not medical advice and cannot "
    "diagnose anything. Please talk to a doctor about your results. Do not upload personal "
    "details such as your name or phone number.</div>",
    unsafe_allow_html=True,
)

chain = load_chain()
tab_report, tab_ask = st.tabs(["📄 Explain my report", "💬 Ask a question"])

# ---------- Tab 1: explain a report ----------
with tab_report:
    section("Report input")
    st.caption("Each line should look like: `Hemoglobin  10.2  g/dL  12.0 - 15.5`")
    uploaded = st.file_uploader("Upload report (.pdf, .docx, .txt, .csv or .json)", type=SUPPORTED_TYPES)
    pasted = st.text_area("...or paste report text", height=140)
    include_normal = st.checkbox("Also explain normal results", value=False)

    report_text = ""
    if uploaded is not None:
        try:
            report_text = extract_text(uploaded, uploaded.name)
        except Exception as e:
            st.error(f"Could not read this file: {e}")
        if uploaded is not None and not report_text.strip() and uploaded.name.lower().endswith(".pdf"):
            st.warning(
                "No text found in this PDF. It may be a scanned image, which this app "
                "cannot read yet. Try a text-based PDF, a .docx file, or paste the text."
            )
    elif pasted.strip():
        report_text = pasted

    if st.button("Generate report summary", key="report_btn"):
        if not report_text.strip():
            st.info("Please upload a file or paste some text first.")
        else:
            results = parse_report(report_text)
            used_fallback = False
            if not results:  # second try: accept lines that have no reference range
                results = parse_report(report_text, allow_no_range=True)
                used_fallback = bool(results)

            with st.expander("Text read from your file (for checking)"):
                st.text(report_text[:3000] or "(nothing was read)")

            if not results:
                st.error(
                    "No test results were found. Each test should be on one line with a "
                    "number, for example: Hemoglobin  10.2  g/dL  12.0 - 15.5. "
                    "Open the box above to see what was read from your file. "
                    "You can also use the 'Ask a question' tab."
                )
            else:
                if used_fallback:
                    st.info(
                        "No reference ranges were found in this report, so results cannot be "
                        "marked high or low. I will explain what each test measures instead."
                    )
                section("Test results")
                st.markdown(summary_html(results), unsafe_allow_html=True)
                st.markdown(table_html(results), unsafe_allow_html=True)

                chosen = [r for r in results if include_normal or r.status != "normal"]
                if not chosen:
                    st.success("All results are within the ranges printed on your report.")
                else:
                    if len(chosen) > MAX_QUESTIONS:
                        st.info(f"Showing the first {MAX_QUESTIONS} of {len(chosen)} results.")
                        chosen = chosen[:MAX_QUESTIONS]

                    section("Interpretation notes")
                    for r in chosen:
                        status_text = "NO RANGE" if r.status == "unknown" else r.status.upper()
                        with st.container(border=True):
                            st.markdown(
                                f"<div class='note-head note-{r.status}'>"
                                f"{html.escape(r.name)} &nbsp;·&nbsp; {r.value:g} "
                                f"{html.escape(r.unit)} &nbsp;·&nbsp; {status_text}</div>",
                                unsafe_allow_html=True,
                            )
                            with st.spinner("Searching trusted sources..."):
                                st.markdown(ask(chain, r.to_question()))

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
            with st.spinner("Searching trusted sources..."):
                st.markdown(ask(chain, question.strip()))

# ---------- Footer ----------
st.markdown(
    "<div class='footer'>Information from MedlinePlus.gov, U.S. National Library of Medicine. "
    "Reference ranges differ between laboratories: always compare with the range printed on "
    "your own report.<br>This tool does not provide medical advice, diagnosis or treatment.</div>",
    unsafe_allow_html=True,
)