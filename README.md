# RAG Document Chatbot

Ask questions about PDF documents and get answers **with page-level citations**.
Built with Python, PostgreSQL + pgvector, sentence-transformers, the Gemini API and Streamlit.
Runs entirely on free-tier services.

**[Live demo](<https://chaitanya-rag-bot.streamlit.app/>)** · 

> The live demo runs on free hosting and may take about a minute to wake up if it has been idle.

![Chat with sources](Docs/chat.png)

## What it does

- Upload a PDF (or use the sample documents) and ask questions in plain English
- Answers are generated **only from the document's content**, with numbered citations (file and page)
- Says *"I couldn't find that in the document"* instead of guessing
- Each visitor gets a private session: uploads are invisible to others, and files older than 24 hours are deleted the next time a visitor uploads one

## How it works

```mermaid
flowchart LR
  subgraph Ingestion
    A[PDF upload] --> B[Extract text per page]
    B --> C[Split into overlapping chunks]
    C --> D[Create 384-dim embeddings]
    D --> E[(PostgreSQL + pgvector)]
  end
  subgraph Query
    Q[Question] --> QE[Embed question]
    QE --> S[Cosine similarity search, top k]
    E --> S
    S --> P[Build prompt with numbered context]
    P --> G[Gemini API]
    G --> R[Answer with citations]
  end
```

1. **Ingestion:** `pypdf` extracts text page by page. Text is split into ~1,000-character chunks with 150 characters of overlap, preferring sentence boundaries. Each chunk is embedded with `all-MiniLM-L6-v2` and stored with its page number.
2. **Retrieval:** the question is embedded and the closest chunks are found with a pgvector cosine-distance query (HNSW index).
3. **Generation:** the top chunks are placed in a prompt with strict rules (use only the context, cite sources, admit when the answer is missing) and sent to Gemini at low temperature.

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`, runs locally) |
| Vector store | PostgreSQL + pgvector (HNSW index) |
| LLM | Google Gemini API (free tier) |
| UI | Streamlit |
| API (optional) | FastAPI + Uvicorn |
| Hosting | Streamlit Community Cloud + Neon (free tiers) |
| Local database | pgvector in a Docker container |

## Design decisions

- **One database for everything.** Text, metadata and vectors live in PostgreSQL, so retrieval can use ordinary SQL (joins, filters, transactions) instead of a separate vector service.
- **Chunks never cross page boundaries**, so every citation points to an exact page.
- **Per-session isolation.** Each upload is stamped with a session ID and every search is filtered by it, alongside shared sample documents.
- **Guardrails for a public demo:** file-size, page-count and documents-per-session limits, a global storage cap, and cleanup of expired uploads whenever a visitor adds a file.
- **Error handling:** Gemini errors, such as an exhausted quota, are caught and shown as friendly messages instead of stack traces.
- **Secrets** are kept out of the code (`.env` locally, the host's secrets store when deployed).
- **Hosting choice:** I evaluated free options at build time (Nov 2026). Hugging Face Spaces now requires a paid plan for Docker apps, so I chose Neon (free Postgres with pgvector) and Streamlit Community Cloud.

## Run it locally

You need Python 3.12, a Gemini API key and PostgreSQL with pgvector. With Docker, this starts the database:

```bash
docker run -d --name rag-db -e POSTGRES_PASSWORD=choose-a-password -p 127.0.0.1:5432:5432 pgvector/pgvector:pg17
```

For that container, `DATABASE_URL` in `.env` is `postgresql://postgres:choose-a-password@localhost:5432/postgres`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (use source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
cp .env.example .env              # fill in DATABASE_URL, GEMINI_API_KEY, GEMINI_MODEL
python ingest.py data/your-sample.pdf
python -m streamlit run streamlit_app.py
```

The optional FastAPI service (`pip install -r requirements-api.txt`, then `python -m uvicorn app.main:app --reload`) exposes `/health`, `/documents`, `/upload` and `/ask`; the matching UI is `streamlit_app_api.py`.

## Evaluation

`evaluate.py` measures the steps before Gemini on the public SQuAD 1.1 dev set: 2,067 passages in 48 documents and 1,000 randomly chosen questions. Results on one laptop (AMD Ryzen 5 5500U, no GPU):

| Measure | Result |
|---|---|
| Correct passage in the top 1 / 3 / 5 | 62.1% / 79.8% / 84.9% |
| MRR@5 | 0.713 |
| Retrieval time (embed the question, connect, search) | p50 85 ms, p95 101 ms |
| Ingesting a 60-page PDF (174 chunks) | 8.5 s |
| Another visitor's chunks returned in 1,000 searches | 0 |

These are local results, not measurements of the hosted demo, and they do not cover the quality of Gemini's answers. SQuAD questions often reuse the passage's words, so other documents may give different results. At this size (2,487 chunks), PostgreSQL chose an exact scan over the HNSW index.

The commands to repeat it are at the top of `evaluate.py`. It uses its own local database and never the one in `.env`.

## Project structure

```
app/
  config.py          settings and demo limits
  pdf_reader.py      PDF text extraction
  chunker.py         overlapping chunking
  embedder.py        embedding model
  database.py        PostgreSQL + pgvector access
  ingest_service.py  ingestion pipeline with limits
  llm.py             prompt building and Gemini calls
  rag.py             question -> answer pipeline
  main.py            FastAPI service
streamlit_app.py     hosted UI (direct mode, per-visitor sessions)
streamlit_app_api.py UI that talks to the FastAPI service
ingest.py, ask.py, search_docs.py   command-line tools
evaluate.py          retrieval quality, speed and isolation measurements
```

## Limitations and next steps

- Each question is answered independently (no conversation memory for follow-ups)
- Text-based PDFs only (scanned documents would need OCR)
- No re-ranking or hybrid keyword search yet
- Free-tier hosting sleeps when idle and shares one Gemini quota
- Approximate vector search combined with filters can return fewer results at large scale

## License

MIT