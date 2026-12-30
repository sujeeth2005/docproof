"""Entry point for Vercel. Locally, run docproof.api:app instead."""
import os

os.environ.setdefault("EMBEDDER", "lsa")
os.environ.setdefault("MAX_MB", "4")            # Vercel refuses requests over 4.5 MB
os.environ.setdefault("MAX_CHUNKS", "1500")
os.environ.setdefault("MAX_COLLECTIONS", "5")
if os.getenv("LLM_API_KEY"):  # the key is the only setting to add on Vercel
    os.environ.setdefault("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    os.environ.setdefault("LLM_MODEL", "gemini-3.5-flash-lite")

from docproof.api import app  # noqa: E402, F401
