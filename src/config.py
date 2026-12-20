"""
This is the config file which is take only .env setup and the Generator model.    
"""

from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path = base_dir/'.env')

DATA_DIR = base_dir/ "data"
JSON_DIR = DATA_DIR / "lab_tests" / "json"                 # lab test pages (scraper)
HEALTH_TOPICS_DIR = DATA_DIR / "health_topics" / "json"    # health topics (XML converter)
CHROMA_DIR = base_dir/ "chroma_db"                        # vector database folder
SAMPLE_DIR = base_dir / "sample_reports"
XML_DIR = DATA_DIR / "xml"     

def _secret(name):
    """Environment variable (.env or Streamlit Cloud) first, then st.secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:  # no secrets file / not running under Streamlit
        return None


GOOGLE_API_KEY = _secret("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Add it to .env (local) or Streamlit Secrets (cloud).")

# make LangSmith settings visible to LangChain when they come from Streamlit secrets
for _name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT", "LANGSMITH_ENDPOINT"):
    _value = _secret(_name)
    if _value:
        os.environ.setdefault(_name, _value)

model = ChatGoogleGenerativeAI(
    model = 'gemini-3.5-flash-lite',
    api_key = GOOGLE_API_KEY,
    temperature = 0.2,
    max_output_tokens = 1000
)

