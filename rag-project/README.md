# 📚 Simple RAG with Claude

A minimal, readable **Retrieval-Augmented Generation (RAG)** project in Python.
Documents are chunked, embedded locally (sentence-transformers), stored in a
NumPy vector index, and answered with Claude using only the retrieved context.

## How it works

```
Documents (.txt/.md/.pdf)
   │  load → chunk → embed
   ▼
Vector index (index/)
   ▲
Question → embed → top-k similar chunks → Claude → grounded answer + sources
```

## Project structure

```
rag-project/
├── main.py              # CLI (ingest / ask / chat)
├── data/                # put your documents here
├── src/rag/
│   ├── loader.py        # read txt, md, pdf
│   ├── chunker.py       # overlapping text chunks
│   ├── embedder.py      # local embeddings
│   ├── vector_store.py  # NumPy cosine-similarity store
│   ├── generator.py     # Claude answer generation
│   └── pipeline.py      # ties everything together
└── tests/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your ANTHROPIC_API_KEY
```

## Usage

```bash
# 1. Build the index from the files in data/
python main.py ingest --data data

# 2. Ask a question
python main.py ask "What are the benefits of RAG?"

# 3. Or chat interactively
python main.py chat
```

## Run tests

```bash
pytest
```

## Ideas to extend

- Swap the NumPy store for FAISS or ChromaDB
- Add a reranker for better retrieval
- Build a Streamlit / FastAPI front end
- Add conversation memory in `chat`

## License

MIT
