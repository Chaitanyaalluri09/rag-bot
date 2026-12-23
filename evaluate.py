"""Measure retrieval quality, speed and visitor isolation. It never calls Gemini.

Start a local database once:
    docker run -d --name rag-eval -e POSTGRES_PASSWORD=eval -p 127.0.0.1:5544:5432 pgvector/pgvector:pg17

Then run:
    python evaluate.py
    python evaluate.py --pdf data/your-sample.pdf    (also times ingesting that PDF)

It uses the public SQuAD 1.1 dev set: questions written by people, each about one known passage.
Every passage is stored as one page, so a hit means the citation points to the right page.
It works in its own database, which it deletes at the end, and refuses to use a remote server.
"""

import argparse
import json
import os
import random
import time
import urllib.request
from statistics import median, quantiles
from urllib.parse import urlparse

import psycopg

SERVER = os.getenv("EVAL_SERVER", "postgresql://postgres:eval@127.0.0.1:5544")
DATABASE = "rag_evaluation"
if urlparse(SERVER).hostname not in ("127.0.0.1", "localhost"):
    raise SystemExit("EVAL_SERVER must be a local database server.")
# Set before the app is imported, so the DATABASE_URL in .env (the hosted database) is never used.
os.environ["DATABASE_URL"] = f"{SERVER}/{DATABASE}"

from app.chunker import chunk_pages  # noqa: E402
from app.database import add_document, get_connection, init_db, search  # noqa: E402
from app.embedder import embed_texts  # noqa: E402
from app.ingest_service import ingest_pdf  # noqa: E402

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
SQUAD_FILE = os.path.join("data", "squad-dev-v1.1.json")
QUESTIONS = 1000
K = 5


def replace_database(create):
    with psycopg.connect(f"{SERVER}/postgres", autocommit=True) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {DATABASE} WITH (FORCE)")
        if create:
            conn.execute(f"CREATE DATABASE {DATABASE}")


def load_squad():
    if not os.path.exists(SQUAD_FILE):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(SQUAD_URL, SQUAD_FILE)
    with open(SQUAD_FILE, encoding="utf-8") as f:
        return json.load(f)["data"]


def store_passages(conn, articles):
    """Store every article as a document and return its questions with their correct page."""
    documents, questions = [], []
    for article in articles:
        pages = [(n, p["context"]) for n, p in enumerate(article["paragraphs"], start=1)]
        documents.append((article["title"], chunk_pages(pages)))
        for page, paragraph in enumerate(article["paragraphs"], start=1):
            questions += [(q["question"], article["title"], page) for q in paragraph["qas"]]

    # One call for all chunks is faster than one call per document.
    vectors = embed_texts([c["content"] for _, chunks in documents for c in chunks])
    start = 0
    for title, chunks in documents:
        add_document(conn, title, chunks, vectors[start : start + len(chunks)])
        start += len(chunks)
    conn.execute("ANALYZE")
    passages = sum(len(a["paragraphs"]) for a in articles)
    print(f"Stored {len(documents)} documents, {passages} passages, {start} chunks")
    return questions


def measure_quality(conn, sample, vectors):
    ranks = []
    for (_, title, page), vector in zip(sample, vectors):
        found = [(r["filename"], r["page"]) for r in search(conn, vector, k=K)]
        ranks.append(found.index((title, page)) + 1 if (title, page) in found else None)
    for k in (1, 3, K):
        hits = sum(rank is not None and rank <= k for rank in ranks)
        print(f"Correct passage in the top {k}: {hits / len(ranks):.1%}")
    print(f"MRR@{K}: {sum(1 / rank for rank in ranks if rank) / len(ranks):.3f}")


def measure_latency(sample):
    """Time the steps before Gemini, as answer_question() does them."""
    times = []
    for question, _, _ in sample[:200]:
        started = time.perf_counter()
        vector = embed_texts([question])[0]
        with get_connection() as conn:
            search(conn, vector, k=K)
        times.append((time.perf_counter() - started) * 1000)
    print(f"Retrieval time: p50 {median(times):.0f} ms, p95 {quantiles(times, n=20)[-1]:.0f} ms")


def measure_isolation(conn, vectors):
    """Share the documents between nobody, Alice and Bob, then search as Alice."""
    conn.execute(
        "UPDATE documents SET session_id = CASE id % 3 WHEN 1 THEN 'alice' WHEN 2 THEN 'bob' END"
    )
    bobs = {
        row[0]
        for row in conn.execute("SELECT filename FROM documents WHERE session_id = 'bob'")
    }
    if not bobs:
        raise RuntimeError("Bob owns no documents, so this check would prove nothing.")
    leaks = sum(
        r["filename"] in bobs for v in vectors for r in search(conn, v, k=K, session_id="alice")
    )
    print(f"Bob's chunks returned to Alice in {len(vectors)} searches: {leaks}")


def measure_ingestion(path):
    times = []
    for _ in range(3):
        started = time.perf_counter()
        info = ingest_pdf(path)
        times.append(time.perf_counter() - started)
    print(
        f"Ingesting {info['pages']} pages ({info['chunks']} chunks): "
        f"median of 3 runs {median(times):.1f} s"
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval on a local database.")
    parser.add_argument("--pdf", help="also time ingesting this PDF")
    args = parser.parse_args()

    articles = load_squad()
    replace_database(create=True)
    try:
        with get_connection() as conn:
            init_db(conn)
            questions = store_passages(conn, articles)
            # The fixed seed selects the same questions on every run.
            sample = random.Random(42).sample(questions, QUESTIONS)
            vectors = embed_texts([question for question, _, _ in sample])
            measure_quality(conn, sample, vectors)
            measure_latency(sample)
            measure_isolation(conn, vectors)
        if args.pdf:
            measure_ingestion(args.pdf)
    finally:
        replace_database(create=False)


if __name__ == "__main__":
    main()
