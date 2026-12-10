import argparse
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

from services.rag_service import build_index

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build local FAISS/vector knowledge index.")
    parser.add_argument(
        "--allow-local-fallback",
        action="store_true",
        help="Use local TF-IDF fallback if OpenAI embeddings are unavailable.",
    )
    args = parser.parse_args()
    print(build_index(allow_local_fallback=args.allow_local_fallback or os.getenv("ALLOW_LOCAL_RAG_FALLBACK", "1") == "1"))
