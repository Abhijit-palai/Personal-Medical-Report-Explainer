"""
MedlinePlus Lab Tests scraper (for a RAG knowledge base)

Usage:
    pip install requests beautifulsoup4
    python scrape_medlineplus.py              # scrape all lab test pages
    python scrape_medlineplus.py --limit 20   # scrape only the first 20 (good for testing)
    python scrape_medlineplus.py --xml        # also download the Health Topic XML zip

Output folder structure:
    data/
      lab_tests/
        txt/    <- clean text files (feed these to your RAG)
        json/   <- same content + metadata (source URL, title, date)
      xml/      <- health topic XML zip (only with --xml)
      index.json

Credit: Information is from MedlinePlus.gov (National Library of Medicine).
Show this credit in your app. This is not medical advice.
"""

import argparse
import json
import re
import time
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

BASE = "https://medlineplus.gov"
INDEX_URL = f"{BASE}/lab-tests/"
XML_PAGE = f"{BASE}/xml.html"

OUT = Path("data")
TXT_DIR = OUT / "lab_tests" / "txt"
JSON_DIR = OUT / "lab_tests" / "json"
XML_DIR = OUT / "xml"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (educational RAG project; contact: your-email@example.com)"
}
DELAY = 1.0  # seconds between requests, be polite to the server


def get(url, retries=3):
    """GET with retries. Returns response or None."""
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 200:
                return r
            print(f"  status {r.status_code} for {url}")
        except requests.RequestException as e:
            print(f"  error ({attempt}/{retries}): {e}")
        time.sleep(2 * attempt)
    return None


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80] or "page"


def collect_test_links():
    """Find all lab test page links on the index page."""
    r = get(INDEX_URL)
    if r is None:
        raise SystemExit("Could not load the lab tests index page.")
    soup = BeautifulSoup(r.text, "html.parser")

    links = {}
    for a in soup.find_all("a", href=True):
        url = urljoin(INDEX_URL, a["href"]).split("#")[0]
        path = urlparse(url).path
        # new style: /lab-tests/some-test/   old style: /labtests/sometest.html
        new_style = re.fullmatch(r"/lab-tests/[^/]+/?", path)
        old_style = re.fullmatch(r"/labtests/[^/]+\.html", path)
        if (new_style or old_style) and urlparse(url).netloc.endswith("medlineplus.gov"):
            if path.rstrip("/") == "/lab-tests":
                continue
            links[url] = a.get_text(strip=True)
    return links


def extract_page(html, url):
    """Return (title, clean_text) from a lab test page."""
    soup = BeautifulSoup(html, "html.parser")

    h1 = soup.find("h1")
    title = h1.get_text(strip=True) if h1 else (soup.title.get_text(strip=True) if soup.title else url)

    # Try common content containers, fall back to whole body
    main = (
        soup.find(id="mplus-content")
        or soup.find("main")
        or soup.find("article")
        or soup.body
    )

    # Remove noise
    for tag in main.find_all(["script", "style", "nav", "footer", "header", "form", "noscript", "aside"]):
        tag.decompose()

    lines = []
    for el in main.find_all(["h1", "h2", "h3", "p", "li"]):
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        if el.name in ("h1", "h2", "h3"):
            lines.append(f"\n## {text}")
        elif el.name == "li":
            lines.append(f"- {text}")
        else:
            lines.append(text)

    # Drop exact duplicate consecutive lines
    cleaned = []
    for line in lines:
        if not cleaned or cleaned[-1] != line:
            cleaned.append(line)

    return title, "\n".join(cleaned).strip()


def scrape_lab_tests(limit=None):
    TXT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_DIR.mkdir(parents=True, exist_ok=True)

    links = collect_test_links()
    items = list(links.items())
    if limit:
        items = items[:limit]
    print(f"Found {len(links)} lab test links. Scraping {len(items)}...")

    index = []
    for i, (url, link_text) in enumerate(items, 1):
        slug = slugify(urlparse(url).path.strip("/").split("/")[-1].replace(".html", ""))
        txt_path = TXT_DIR / f"{slug}.txt"
        json_path = JSON_DIR / f"{slug}.json"

        # Resume support: skip pages already saved
        if json_path.exists():
            print(f"[{i}/{len(items)}] skip (already saved): {slug}")
            index.append(json.loads(json_path.read_text(encoding="utf-8")) | {"text": None})
            continue

        print(f"[{i}/{len(items)}] {url}")
        r = get(url)
        if r is None:
            print("  failed, skipping")
            continue

        title, text = extract_page(r.text, r.url)
        if len(text) < 200:
            print("  very little text found, skipping")
            continue

        record = {
            "title": title,
            "source": "MedlinePlus.gov (National Library of Medicine)",
            "url": r.url,
            "scraped_on": str(date.today()),
            "text": text,
        }

        txt_path.write_text(f"{title}\nSource: {r.url}\n\n{text}\n", encoding="utf-8")
        json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        index.append({k: v for k, v in record.items() if k != "text"})
        time.sleep(DELAY)

    (OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone. Saved {len(index)} pages in {TXT_DIR.parent}")


def download_xml():
    """Download the compressed Health Topic XML linked from the XML page."""
    XML_DIR.mkdir(parents=True, exist_ok=True)
    r = get(XML_PAGE)
    if r is None:
        print("Could not load XML page.")
        return
    soup = BeautifulSoup(r.text, "html.parser")
    zips = [urljoin(XML_PAGE, a["href"]) for a in soup.find_all("a", href=True) if a["href"].lower().endswith(".zip")]
    if not zips:
        print("No .zip link found. Open https://medlineplus.gov/xml.html and download manually.")
        return
    url = zips[0]  # newest file is listed first
    print(f"Downloading {url}")
    data = get(url)
    if data is None:
        return
    out = XML_DIR / Path(urlparse(url).path).name
    out.write_bytes(data.content)
    print(f"Saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="max number of lab test pages")
    parser.add_argument("--xml", action="store_true", help="also download Health Topic XML zip")
    args = parser.parse_args()

    scrape_lab_tests(args.limit)
    if args.xml:
        download_xml()