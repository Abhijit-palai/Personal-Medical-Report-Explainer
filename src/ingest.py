"""
src/ingest.py
Builds the knowledge base (Chroma vector database) for the RAG app.

It combines TWO data sources:
  1. Lab test pages   -> JSON files made by scripts/scrape_medlineplus.py
                         (data/lab_tests/json/*.json)
  2. Health topics    -> MedlinePlus Health Topic XML (zip or xml)
                         (data/xml/*.zip or *.xml), read directly here

Steps:
  load lab tests + health topics -> split into chunks -> embed -> save to Chroma

Run from the project root:
    python -m src.ingest

Credit: information is from MedlinePlus.gov (U.S. National Library of Medicine).
"""

import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import JSON_DIR, XML_DIR
from src.vec_store import get_vector_store

SOURCE_NAME = "MedlinePlus.gov (National Library of Medicine)"
MIN_SUMMARY_CHARS = 100  # skip health topics with almost no text


# ======================================================================
# Source 1: lab test pages (JSON files created by the scraper)
# ======================================================================
def load_lab_tests() -> list[Document]:
    """Read every JSON file in data/lab_tests/json and turn it into a Document."""
    docs = []
    for f in sorted(JSON_DIR.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        docs.append(
            Document(
                page_content=d["text"],
                # metadata travels with every chunk, so answers can cite the source
                metadata={
                    "title": d["title"],
                    "url": d["url"],
                    "source": d["source"],
                    "type": "lab_test",
                },
            )
        )
    print(f"Lab tests     : {len(docs)} pages")
    return docs


# ======================================================================
# Source 2: health topics (MedlinePlus Health Topic XML)
# ======================================================================
def find_xml_file() -> Path | None:
    """Return the newest .zip/.xml file in data/xml, or None if there is none."""
    files = sorted(list(XML_DIR.glob("*.zip")) + list(XML_DIR.glob("*.xml")))
    return files[-1] if files else None


def read_xml_bytes(path: Path) -> bytes:
    """Read the XML content, opening the zip first if needed."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            xml_name = next(n for n in z.namelist() if n.lower().endswith(".xml"))
            return z.read(xml_name)
    return path.read_bytes()


def html_to_text(html: str) -> str:
    """The topic summary is HTML; convert it to clean text (keeps bullet points)."""
    soup = BeautifulSoup(html or "", "html.parser")
    for li in soup.find_all("li"):
        li.replace_with("\n- " + li.get_text(" ", strip=True) + "\n")
    text = soup.get_text(" ")
    text = re.sub(r"[ \t]+", " ", text)         # collapse repeated spaces
    text = re.sub(r"\n\s*\n+", "\n\n", text)    # collapse blank lines
    return text.strip()


def load_health_topics() -> list[Document]:
    """Read the MedlinePlus Health Topic XML and turn each English topic into a Document."""
    xml_file = find_xml_file()
    if xml_file is None:
        print(
            f"Health topics : no XML found in {XML_DIR} (skipped). "
            "Download it with: python scripts/scrape_medlineplus.py --limit 1 --xml"
        )
        return []

    root = ET.fromstring(read_xml_bytes(xml_file))
    docs = []
    for topic in root.iter("health-topic"):
        if topic.get("language") != "English":
            continue  # skip Spanish topics

        title = topic.get("title", "").strip()
        summary = html_to_text(topic.findtext("full-summary", default=""))
        if not title or len(summary) < MIN_SUMMARY_CHARS:
            continue

        # "Also called" gives synonyms (e.g. "Periods"), which helps search
        also_called = [a.text.strip() for a in topic.findall("also-called") if a.text]
        parts = [title]
        if also_called:
            parts.append("Also called: " + ", ".join(also_called))
        parts.append(summary)

        docs.append(
            Document(
                page_content="\n\n".join(parts),
                metadata={
                    "title": title,
                    "url": topic.get("url", "").strip(),
                    "source": SOURCE_NAME,
                    "type": "health_topic",
                },
            )
        )
    print(f"Health topics : {len(docs)} topics (from {xml_file.name})")
    return docs


# ======================================================================
# Build the vector database
# ======================================================================
def load_documents() -> list[Document]:
    """Combine both sources into one list."""
    return load_lab_tests() + load_health_topics()


def main():
    # 1. Load everything
    docs = load_documents()
    if not docs:
        raise SystemExit("No data found. Run the scraper (and download the XML) first.")
    print(f"Total pages   : {len(docs)}")

    # 2. Split pages into small overlapping chunks (better for search than whole pages)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        add_start_index=True,  # remembers where each chunk starts in its page
    )
    chunks = splitter.split_documents(docs)  # metadata is copied to every chunk
    print(f"Total chunks  : {len(chunks)}")

    # 3. Embed the chunks and save them in Chroma
    vec_store = get_vector_store()
    vec_store.reset_collection()  # clear old data so re-running never creates duplicates
    vec_store.add_documents(chunks)
    print("Done. Vector database is ready.")


if __name__ == "__main__":
    main()