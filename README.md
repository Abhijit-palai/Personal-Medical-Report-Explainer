# Personal Medical Report Explainer

A Retrieval-Augmented Generation (RAG) app that explains medical documents (lab reports, doctor's notes, prescriptions) in plain language, using trusted MedlinePlus data and citing its sources.

> **Disclaimer:** This project is for educational purposes only. It is not medical advice and cannot diagnose anything. Always talk to a qualified healthcare professional about your results.

---

## Overview

Medical reports are full of terms and numbers that most people cannot interpret. This app lets a user upload a document (PDF, DOCX, CSV and more) or ask a question, and returns a short, plain-language explanation of each item in it.

Instead of letting an AI answer from memory, the app first **retrieves** relevant pages from a knowledge base built from MedlinePlus (U.S. National Library of Medicine), then asks the LLM (Google Gemini) to explain using only that material. Every answer lists its sources. If the knowledge base has no answer, the app says so and links to trusted pages instead of guessing.

## Problem Statement

- Patients receive lab reports and clinical notes they cannot easily understand, which causes anxiety and confusion.
- General chatbots can give confident but wrong or unsourced medical answers.
- Reports come in many formats and layouts, so one fixed parser rarely works for all of them.

## Objectives

1. Explain lab results, diagnoses, findings and medicines in simple language.
2. Ground every answer in trusted sources and show where it came from.
3. Refuse to guess: admit when the knowledge base has no answer and point to a reliable source.
4. Accept many document types and layouts, not one specific report.
5. Protect privacy by removing personal details before text is sent to an AI.
6. Stay safe: explain, never diagnose or advise on medicines.

## Key Features

- **Any-document upload:** PDF, DOCX, TXT, MD, CSV, JSON, XLSX, HTML, plus optional image / scanned PDF reading.
- **Universal document understanding:** an AI step extracts test results, diagnoses, findings, medicines and advice from any layout, with a regex parser as a no-AI fallback for simple lab lines.
- **Numbers checked in code:** low / high / normal is calculated by Python against the reference range printed on the document, not decided by the LLM.
- **Source-cited answers:** each answer ends with the titles and URLs of the pages it used.
- **Safe fallback:** when nothing relevant is retrieved, the bot says so and shares MedlinePlus search links built in code (so the model never invents URLs).
- **Streaming answers:** responses appear as they are written.
- **Privacy:** names, phone numbers, IDs, addresses and emails are removed (best effort) before text is sent to Gemini; the app shows exactly what is sent.
- **Safety rules in the prompt:** no diagnosis, no medicine advice, emergency-symptom handling, ignores instructions hidden inside documents.
- **Report-style UI:** Streamlit interface designed to look like a laboratory report.
- **Observability:** every run is traced in LangSmith (tracing only, no evaluation datasets).
- **Extensible knowledge base:** add any trusted web page by listing its URL in `data/extra_urls.txt`.

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python 3.11+ |
| LLM | Google Gemini (`gemini-3.5-flash-lite`) via `langchain-google-genai` |
| Orchestration | LangChain (LCEL) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face) |
| Vector database | ChromaDB |
| UI | Streamlit |
| Tracing | LangSmith |
| Document reading | `pdfplumber`, `python-docx`, `openpyxl`, `beautifulsoup4`, `csv`, `json` |
| Data source | MedlinePlus lab tests and Health Topic XML (NLM) |
| Validation | Pydantic (structured LLM output) |

## System Architecture

```mermaid
flowchart TD
    subgraph Offline["Offline: build the knowledge base"]
        A1[MedlinePlus lab test pages] -->|scrape_medlineplus.py| B[JSON files]
        A2[MedlinePlus Health Topic XML] --> C[ingest.py]
        A3[Extra URLs in extra_urls.txt] --> C
        B --> C
        C -->|split into chunks, embed| D[(ChromaDB)]
    end

    subgraph Online["Online: Streamlit app"]
        U[User uploads document or asks a question] --> R[report_parser.py: read file to text]
        R --> P[Redact personal details]
        P --> X[document.py: AI extracts items]
        X --> N[Numbers checked in code]
        N --> Q[One question per item]
        U2[Direct question] --> Q
        Q --> CH[chain.py]
        D --> CH
        CH -->|answer + sources, streamed| UI[Report-style UI]
    end

    CH -.traces.-> LS[LangSmith]
```

## RAG Pipeline

**Ingestion (run once, or when data changes)**

1. **Collect:** the scraper saves MedlinePlus lab test pages as JSON; the Health Topic XML (English topics only) and optional extra URLs are read directly by `ingest.py`.
2. **Chunk:** `RecursiveCharacterTextSplitter`, chunk size 1000, overlap 150. Metadata (title, URL, source, type) is copied to every chunk.
3. **Embed:** `all-MiniLM-L6-v2` turns each chunk into a vector.
4. **Store:** vectors go into a persistent Chroma collection (`medical_report`). The collection is reset on every run to avoid duplicates.

**Query (every question)**

1. **Retrieve:** the question is embedded and the top 4 most similar chunks are fetched (similarity search).
2. **Build context:** each chunk is labelled `[Source: title | url]`.
3. **Prompt:** the system prompt (rules and safety) receives the context, the question and fallback links.
4. **Generate:** Gemini writes the answer using only the context.
5. **Stream and cite:** the answer streams to the UI and ends with a Sources line, or fallback links if nothing relevant was found.

## Project Structure

```
Personal-Medical-Report-Explainer/
├── app.py                      # Streamlit UI (report-style design, streaming)
├── requirements.txt
├── README.md
├── .env                        # API keys (never commit)
├── .env.example                # template without real keys
├── .gitignore
├── .streamlit/
│   └── config.toml             # forces the light theme
├── scripts/
│   └── scrape_medlineplus.py   # downloads lab test pages (+ optional XML zip)
├── src/
│   ├── config.py               # paths, models, RAG settings, LLM object
│   ├── vectorstore.py          # the single place the Chroma DB is defined
│   ├── ingest.py               # builds the vector database (3 data sources)
│   ├── retriever.py            # returns the top-k retriever
│   ├── prompts.py              # system prompt, safety rules, disclaimer
│   ├── chain.py                # retrieval + prompt + LLM + fallback links
│   ├── report_parser.py        # file readers, redaction, regex lab parser
│   ├── document.py             # universal AI document understanding
│   └── diagnose.py             # checks what is inside the vector DB
├── data/                       # created by the scripts
│   ├── lab_tests/{txt,json}/
│   ├── xml/                    # MedlinePlus Health Topic XML (zip or xml)
│   ├── extra_urls.txt          # optional extra trusted pages
│   └── index.json
└── chroma_db/                  # vector database (generated, gitignored)
```

## Installation and Setup

**Requirements:** Python 3.11 or newer, a Google AI (Gemini) API key, and optionally a free LangSmith account.

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd Personal-Medical-Report-Explainer

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create your .env file (see next section)

# 5. Download the data (once)
python scripts/scrape_medlineplus.py --xml
# tip: add --limit 20 first to test quickly

# 6. Build the vector database (once, and again whenever data changes)
python -m src.ingest

# 7. Test the pipeline in the terminal (optional)
python -m src.retriever
python -m src.chain

# 8. Start the app
streamlit run app.py
```

Always run the commands from the project root so that `src` can be imported.

## Environment Variables

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your_gemini_api_key

# LangSmith tracing (optional)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_key
LANGSMITH_PROJECT=medical-report-explainer
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

Add `.env` and `chroma_db/` to `.gitignore`. Commit only `.env.example` (same keys, no values).

## Implementation Details

**Data collection.** `scrape_medlineplus.py` reads the MedlinePlus lab tests index, downloads each page politely (1 second delay, retries, resume support) and saves clean text plus JSON with the source URL. With `--xml` it also downloads the compressed Health Topic XML. `ingest.py` converts the English topics (HTML summaries to clean text, with "also called" synonyms) into documents.

**Extra sources.** URLs listed in `data/extra_urls.txt` are downloaded during ingestion, so topics MedlinePlus lacks (for example ultrasound measurements) can be added. Check each site's terms and license first.

**Retrieval.** Top-4 similarity search over Chroma. The shared `vectorstore.py` guarantees ingestion and retrieval use the same embedding model and collection.

**Prompt and safety.** The system prompt requires answers to come only from the retrieved context, forbids diagnosis and medicine advice, handles urgent symptoms first, treats document text as data (prompt-injection defence) and appends a disclaimer. Fallback links are built in `chain.py`, not by the LLM, so URLs are never invented.

**Document understanding.**
1. `report_parser.py` reads the file into text (PDF, DOCX including tables, CSV with flexible column names, JSON, XLSX, HTML, TXT/MD).
2. `redact()` removes names, phone numbers, IDs, addresses and emails.
3. `document.py` asks Gemini (Pydantic structured output) to return items of kind `test_result`, `diagnosis`, `finding`, `medicine` or `advice`. Medicines are copied exactly as written.
4. Python checks each numeric result against its printed reference range and marks it low, high, normal or "no range".
5. Each item becomes a question for the RAG chain. Routine vitals (height, weight, blood pressure and similar) are shown in the summary but not looked up. Duplicate diagnoses are merged.
6. If AI is switched off or fails, a regex parser still reads plain lab lines such as `Hemoglobin 10.2 g/dL 12.0 - 15.5`.

**Scanned files (optional, experimental).** If the user explicitly allows it, a scanned PDF or image is sent whole to Gemini as a file. Personal details cannot be removed from an image, so this is off by default.

**UI.** Streamlit with custom CSS: letterhead, results table with HIGH / LOW / NORMAL flags, summary counts, interpretation notes and a report-style footer. Answers use `st.write_stream`.

## Evaluation and Performance Metrics

No automated evaluation has been implemented. This project uses **LangSmith tracing only**, which lets you inspect each run manually: the question, the retrieved chunks and their sources, the final prompt, the answer, latency and token usage.

Suggested manual checks while developing:

| Check | How |
|---|---|
| Is the database filled? | `python -m src.diagnose` prints chunk counts by source type and tests a query. |
| Does retrieval find the right page? | `python -m src.retriever` and read the returned titles. |
| Are answers grounded? | Open the trace in LangSmith and compare the answer with the retrieved chunks. |
| Does it refuse correctly? | Ask something outside the data and confirm it shows the fallback links. |

Quantitative metrics (retrieval hit rate, faithfulness, answer relevance) are listed under Future Enhancements.

## Results and Analysis

Observed behaviour during development (qualitative, no benchmark numbers):

- **Lab test questions** (for example "What is a lipid panel, and why is it done?") retrieve the matching MedlinePlus pages and return cited explanations.
- **Out-of-scope questions** (for example endometrial thickness before extra sources were added) correctly return "I couldn't find this in my sources" with fallback links, rather than an invented answer. This is intended behaviour for a medical app.
- **Unusual layouts:** a doctor's case sheet that a strict regex parser could not read was handled by the AI extraction step, which identified the diagnosis, findings and medicine.
- **Main bottleneck is data coverage**, not the model: answer quality depends on what is in the knowledge base.
- **Abbreviations** such as "HbA1c" can be harder for the small embedding model to match than full terms.

## Live Demo

🚀 **Try the application:** [Personal Medical Report Explainer](https://5l39rjvtgf82lr96evrrmo.streamlit.app/)

Quick try with a fake report (paste it into the app):

```
Hemoglobin        10.2   g/dL    12.0 - 15.5
LDL Cholesterol   165    mg/dL   < 100
TSH               2.1    mIU/L   0.4 - 4.0
```

Never use real patient reports while testing.

## Future Enhancements

- Add formal evaluation: a test set of questions, retrieval hit rate, faithfulness and relevance scoring with LangSmith datasets.
- Stronger embedding model or hybrid (keyword + vector) search for abbreviations and drug names.
- A reranker to improve the order of retrieved chunks.
- Local OCR (for example Tesseract) so scanned documents do not need to be sent to a cloud model.
- Drug information sources and imaging / ultrasound references in the knowledge base.
- Multi-language support (for example Hindi) for questions and answers.
- Conversation memory for follow-up questions.
- Export the explanation as a PDF.
- Docker image and cloud deployment.

## Limitations

- **Not a medical device.** It explains information; it does not diagnose, treat or replace a doctor.
- **Coverage is limited** to MedlinePlus plus any pages you add. Many topics (brand-name drugs, imaging terms) will return fallback links.
- **AI extraction can make mistakes.** The app asks users to check extracted values against their document.
- **Redaction is best effort.** Names inside free text can slip through. Do not upload documents you are not comfortable sending to a cloud API.
- **Scanned PDFs and photos** need the experimental vision option, which sends the whole file to Gemini and has not been tested extensively.
- **Reference ranges differ between labs.** The app only compares against the range printed on the document.
- **English only**, and not tuned for very long documents (text is capped before AI extraction).
- Explanation count per document is capped (8) to limit cost and waiting time.
- The scraper depends on MedlinePlus page layouts and may need updating if they change.

## Author

**Your Name**
- GitHub: [Abhijit-palai](https://github.com/Abhijit-palai)
- LinkedIn: [Abhijit Palai](https://www.linkedin.com/in/abhijitpalai/)
- Email: pabhijit2021@gmail.com

---

**Data credit:** Health information is from [MedlinePlus.gov](https://medlineplus.gov), U.S. National Library of Medicine. Any extra pages you add keep their own licenses and credits.
