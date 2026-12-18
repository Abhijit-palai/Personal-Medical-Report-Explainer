"""
This is the config file which is take only .env setup and the Generator model.    
"""

from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path = base_dir/'.env')
api_key = os.getenv('GOOGLE_API_KEY')

model = ChatGoogleGenerativeAI(
    model = 'gemini-3.5-flash-lite',
    api_key = api_key,
    temperature = 0.2,
    max_output_tokens = 1000
)