# Agricultural reference knowledge base

Place trusted, legally usable reference documents in this folder before building
FAISS. Supported formats: PDF, TXT, Markdown and CSV. Suggested sources include
current product labels registered for India, ICAR/KVK/State Agricultural
University guidance, and official crop-disease management publications.

Included multi-page reference PDFs (regenerable via `python scripts/generate_knowledge_pdfs.py`):
- `Tomato_Disease_Management_Guide.pdf` (3 pages)
- `Potato_Disease_Management_Guide.pdf` (2 pages)
- `Orchard_and_Field_Crop_Diseases_Guide.pdf` (3 pages)
- `Integrated_Pest_Management_Guide.pdf` (2 pages)
- `Plant_Pathology_Field_Notes.pdf` (2 pages)

Do not place confidential farmer records here. Documents are read locally;
when `scripts/build_faiss_index.py` runs, text chunks are sent to the OpenAI
Embeddings API to create vectors. The resulting FAISS index and chunk metadata
are stored under `instance/faiss_index/` and should be treated as derived data.

Run from `Flask Deployed App` after installing dependencies and setting
`OPENAI_API_KEY`:

```bash
python scripts/build_faiss_index.py
```

Only ingest current, relevant, authoritative documents. Review copyright and
usage rights before indexing. Rebuild the index whenever source documents change.
