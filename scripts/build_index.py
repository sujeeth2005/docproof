"""Build the demo index ahead of time, so a small server starts faster.

    python scripts/build_index.py index.pkl
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from docproof.ingest import load_folder  # noqa: E402
from docproof.search import Index, LsaEmbedder  # noqa: E402

if __name__ == "__main__":
    Index(load_folder(ROOT / "data/corpus"), LsaEmbedder()).save(Path(sys.argv[1]))
