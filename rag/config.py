"""All settings in one place. Values come from the .env file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
FILES_DIR = DATA_DIR / "files"        # the original uploads
LIBRARY_DB = DATA_DIR / "library.db"  # documents, chunks, vectors, keyword index
TABLES_DB = DATA_DIR / "tables.db"    # spreadsheets, as real SQL tables

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-vl:4b-instruct" if LLM_PROVIDER == "ollama" else "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")

# --- Experiment with these. After changing a CHUNK value, press "Re-index" in the app. ---
CHUNK_SIZE = 1000         # characters per chunk
CHUNK_OVERLAP = 150       # characters repeated from the end of the previous chunk
TOP_K = 6                 # chunks given to the AI model
CANDIDATES = 20           # chunks each search method may propose before merging
MAX_ROWS_AS_TEXT = 300    # spreadsheet rows that are also indexed as text (SQL sees every row)

for folder in (DATA_DIR, FILES_DIR):
    folder.mkdir(parents=True, exist_ok=True)
