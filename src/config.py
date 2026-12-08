from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / "env" / ".env"
load_dotenv(ENV_PATH)

DATA_DIR = BASE_DIR / "data"
FAISS_DIR = BASE_DIR / "faiss_store"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

DEFAULT_TOP_K = 5
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100
MIN_SIMILARITY = 0.30