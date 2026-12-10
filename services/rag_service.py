"""FAISS-backed retrieval over locally supplied agricultural reference documents.

Primary architecture uses OpenAI embeddings + FAISS IndexFlatIP.
If native `faiss` cannot load on the host (e.g., Windows Application Control DLL block),
vector similarity uses L2-normalized NumPy inner-product search over `vectors.npy`.
If OpenAI embeddings are unavailable during local indexing and `allow_local_fallback=True`
is passed, an explicit TF-IDF (`local_tfidf`) index is built so retrieval and page
citations can still be validated offline.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"
INDEX_DIR = BASE_DIR / "instance" / "faiss_index"
INDEX_FILE = INDEX_DIR / "index.faiss"
VECTORS_FILE = INDEX_DIR / "vectors.npy"
METADATA_FILE = INDEX_DIR / "chunks.json"
MANIFEST_FILE = INDEX_DIR / "manifest.json"
TFIDF_FILE = INDEX_DIR / "tfidf_vocab.json"
SUPPORTED = {".txt", ".md", ".csv", ".pdf"}
IGNORED_FILES = {"readme.md"}


_FAISS_MODULE = None
_FAISS_CHECKED = False


def _try_import_faiss():
    global _FAISS_MODULE, _FAISS_CHECKED
    if _FAISS_CHECKED:
        return _FAISS_MODULE
    _FAISS_CHECKED = True
    try:
        import faiss
        _FAISS_MODULE = faiss
    except Exception:
        _FAISS_MODULE = None
    return _FAISS_MODULE


def _openai_client():
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    except ImportError as exc:
        raise RuntimeError("Install the openai package to use OpenAI RAG.") from exc


def _read_document_pages(path: Path) -> list[tuple[int | None, str]]:
    """Read a document as (page_number, text) tuples; page_number is 1-based for PDFs."""
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("Install pypdf to index PDF reference documents.") from exc
        reader = PdfReader(str(path))
        return [(page_num, page.extract_text() or "") for page_num, page in enumerate(reader.pages, start=1)]
    return [(None, path.read_text(encoding="utf-8", errors="replace"))]


def _chunks(text: str, size: int = 1100, overlap: int = 160) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    result = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            boundary = text.rfind(". ", start + size // 2, end)
            if boundary > start:
                end = boundary + 1
        result.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return result


def collect_document_chunks(knowledge_dir: Path = KNOWLEDGE_DIR) -> list[dict]:
    """Extract page-labelled chunks from supported files in knowledge_dir."""
    docs: list[dict] = []
    if not knowledge_dir.exists():
        return docs
    for path in sorted(knowledge_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        if path.name.lower() in IGNORED_FILES:
            continue
        source_name = str(path.relative_to(knowledge_dir)).replace("\\", "/")
        chunk_counter = 0
        for page_num, page_text in _read_document_pages(path):
            for chunk in _chunks(page_text):
                docs.append({
                    "source": source_name,
                    "page": page_num,
                    "chunk": chunk_counter,
                    "text": chunk,
                })
                chunk_counter += 1
    return docs


def format_citation(item: dict) -> str:
    """Format a retrieved chunk dict into a human-readable citation string."""
    source = str(item.get("source") or "Unknown source")
    page = item.get("page")
    if page is not None:
        return f"{source} (Page {page})"
    return source


def format_citations(contexts: list[dict]) -> list[dict]:
    """Return deduplicated citation objects preserving source name, page number, and score."""
    seen: set[tuple[str, int | None]] = set()
    citations: list[dict] = []
    for item in contexts:
        source = str(item.get("source") or "Unknown source")
        page = item.get("page")
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)
        citations.append({
            "source": source,
            "page": page,
            "score": item.get("score"),
            "label": format_citation(item),
        })
    return citations


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _fit_tfidf(texts: list[str]) -> tuple[np.ndarray, dict]:
    tokenized = [_tokenize(t) for t in texts]
    n_docs = len(tokenized)
    df: Counter = Counter()
    for tokens in tokenized:
        df.update(set(tokens))
    vocab = sorted(df.keys())
    term_to_idx = {term: idx for idx, term in enumerate(vocab)}
    idf = {term: math.log((n_docs + 1) / (df[term] + 1)) + 1.0 for term in vocab}
    matrix = np.zeros((n_docs, len(vocab)), dtype="float32")
    for row_idx, tokens in enumerate(tokenized):
        counts = Counter(tokens)
        total = max(len(tokens), 1)
        for term, cnt in counts.items():
            col_idx = term_to_idx.get(term)
            if col_idx is not None:
                matrix[row_idx, col_idx] = (cnt / total) * idf[term]
    return _l2_normalize(matrix), {"vocab": vocab, "idf": idf}


def _transform_tfidf(query: str, model_data: dict) -> np.ndarray:
    vocab = model_data["vocab"]
    idf = model_data["idf"]
    term_to_idx = {term: idx for idx, term in enumerate(vocab)}
    tokens = _tokenize(query)
    counts = Counter(tokens)
    total = max(len(tokens), 1)
    vec = np.zeros((1, len(vocab)), dtype="float32")
    for term, cnt in counts.items():
        col_idx = term_to_idx.get(term)
        if col_idx is not None:
            vec[0, col_idx] = (cnt / total) * idf[term]
    return _l2_normalize(vec)


def build_index(
    knowledge_dir: Path = KNOWLEDGE_DIR,
    index_dir: Path = INDEX_DIR,
    client=None,
    allow_local_fallback: bool = False,
) -> dict:
    """Build a local FAISS (or NumPy fallback) index from PDF/TXT/MD/CSV files in knowledge_dir."""
    docs = collect_document_chunks(knowledge_dir)
    if not docs:
        raise RuntimeError(f"No supported reference documents found in {knowledge_dir}.")

    active_client = client if client is not None else _openai_client()
    embedding_backend = "openai"
    tfidf_data = None
    matrix = None

    if active_client is not None:
        try:
            vectors = []
            batch_size = 64
            for start in range(0, len(docs), batch_size):
                batch = [item["text"] for item in docs[start:start + batch_size]]
                response = active_client.embeddings.create(
                    model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
                    input=batch,
                )
                vectors.extend(item.embedding for item in response.data)
            matrix = _l2_normalize(np.asarray(vectors, dtype="float32"))
        except Exception as exc:
            if not allow_local_fallback:
                raise
            print(f"[RAG WARNING] OpenAI embeddings unavailable ({type(exc).__name__}: {exc}); using local_tfidf fallback.", flush=True)
            embedding_backend = "local_tfidf"
    else:
        if not allow_local_fallback:
            raise RuntimeError("OPENAI_API_KEY is required to create the embeddings index.")
        print("[RAG WARNING] OPENAI_API_KEY missing; using local_tfidf fallback.", flush=True)
        embedding_backend = "local_tfidf"

    if embedding_backend == "local_tfidf":
        matrix, tfidf_data = _fit_tfidf([item["text"] for item in docs])

    index_dir.mkdir(parents=True, exist_ok=True)
    index_file = index_dir / "index.faiss"
    vectors_file = index_dir / "vectors.npy"
    metadata_file = index_dir / "chunks.json"
    manifest_file = index_dir / "manifest.json"
    tfidf_file = index_dir / "tfidf_vocab.json"

    faiss = _try_import_faiss()
    if faiss is not None:
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        faiss.write_index(index, str(index_file))
        vector_backend = "faiss"
    else:
        if index_file.exists():
            index_file.unlink()
        vector_backend = "numpy_fallback"

    np.save(vectors_file, matrix)
    metadata_file.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    if tfidf_data is not None:
        tfidf_file.write_text(json.dumps(tfidf_data, ensure_ascii=False), encoding="utf-8")
    elif tfidf_file.exists():
        tfidf_file.unlink()

    manifest = {
        "documents": len({item["source"] for item in docs}),
        "chunks": len(docs),
        "dimension": int(matrix.shape[1]),
        "backend": vector_backend,
        "embedding_backend": embedding_backend,
    }
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["index_file"] = str(index_file if vector_backend == "faiss" else vectors_file)
    return manifest


def retrieve(
    query: str,
    top_k: int = 5,
    index_dir: Path = INDEX_DIR,
    client=None,
) -> list[dict]:
    """Return source- and page-labelled relevant chunks; [] means no indexed evidence."""
    index_file = index_dir / "index.faiss"
    vectors_file = index_dir / "vectors.npy"
    metadata_file = index_dir / "chunks.json"
    manifest_file = index_dir / "manifest.json"
    tfidf_file = index_dir / "tfidf_vocab.json"

    if not metadata_file.exists() or (not index_file.exists() and not vectors_file.exists()):
        return []

    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    if not metadata:
        return []

    manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.exists() else {}
    embedding_backend = manifest.get("embedding_backend", "openai")

    if embedding_backend == "local_tfidf" and tfidf_file.exists():
        tfidf_data = json.loads(tfidf_file.read_text(encoding="utf-8"))
        vector = _transform_tfidf(query, tfidf_data)
    else:
        active_client = client if client is not None else _openai_client()
        if active_client is None:
            return []
        response = active_client.embeddings.create(
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            input=[query],
        )
        vector = _l2_normalize(np.asarray([response.data[0].embedding], dtype="float32"))

    k = min(max(1, top_k), len(metadata))
    faiss = _try_import_faiss()
    if faiss is not None and index_file.exists():
        index = faiss.read_index(str(index_file))
        scores, indices = index.search(vector, k)
        score_list, idx_list = scores[0], indices[0]
    elif vectors_file.exists():
        matrix = np.load(vectors_file)
        sims = (matrix @ vector[0]).astype("float32")
        top_indices = np.argsort(-sims)[:k]
        score_list = [float(sims[i]) for i in top_indices]
        idx_list = [int(i) for i in top_indices]
    else:
        return []

    results = []
    for score, idx in zip(score_list, idx_list):
        if int(idx) >= 0:
            item = dict(metadata[int(idx)])
            item["score"] = round(float(score), 4)
            results.append(item)
    return results
