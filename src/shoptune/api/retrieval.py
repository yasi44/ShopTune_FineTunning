"""Load catalog facts into pgvector and retrieve product-specific evidence."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384
DEFAULT_FACTS_PATH = Path("data/interim/catalog_facts.jsonl")


def _read_fact_blocks(path: str | Path) -> list[dict[str, Any]]:
    """Read Phase 5 JSONL blocks and report malformed rows with their line number."""
    blocks = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                block = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(block, dict) or not isinstance(block.get("product_id"), str):
                raise ValueError(f"{path}:{line_number}: expected a product_id fact block")
            if not isinstance(block.get("facts"), list):
                raise ValueError(f"{path}:{line_number}: expected a facts list")
            blocks.append(block)
    return blocks


def _product_metadata(block: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Extract product columns from optional block metadata and labelled facts."""
    attrs = block.get("attributes")
    attributes = dict(attrs) if isinstance(attrs, Mapping) else {}
    title = str(block.get("title") or "")
    for fact in block["facts"]:
        if isinstance(fact, Mapping) and fact.get("label") == "title":
            title = title or str(fact.get("value") or "")
        elif isinstance(fact, Mapping) and isinstance(fact.get("label"), str):
            attributes.setdefault(fact["label"], fact.get("value", ""))
    return title, str(block.get("category") or ""), attributes


def _load_encoder() -> Any:
    """Load the configured sentence-transformer model only when it is needed."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Catalog loading requires sentence-transformers; install shoptune[retrieval]."
        ) from error
    return SentenceTransformer(MODEL_NAME)


def _connect(database_url: str | None = None) -> Any:
    """Open a registered pgvector connection using an argument or DATABASE_URL."""
    try:
        import psycopg
        from pgvector.psycopg import register_vector
    except ImportError as error:
        raise RuntimeError("Postgres retrieval requires psycopg and pgvector.") from error
    # Keep credentials in configuration or the caller's environment, never source code.
    resolved_url = database_url or os.getenv("DATABASE_URL")
    if not resolved_url:
        raise RuntimeError("Set DATABASE_URL or pass database_url to connect to Postgres.")
    connection = psycopg.connect(resolved_url)
    register_vector(connection)
    return connection


def load_catalog(
    facts_path: str | Path = DEFAULT_FACTS_PATH,
    database_url: str | None = None,
    *,
    encoder: Any | None = None,
) -> int:
    """Upsert Phase 5 products and BGE fact vectors, returning the fact count.

    The optional encoder allows callers and integration tests to provide a model
    directly. Vectors are normalized so cosine distance compares their direction.
    """
    blocks = _read_fact_blocks(facts_path)
    model = encoder or _load_encoder()
    rows: list[tuple[str, str, str]] = []
    with _connect(database_url) as connection:
        with connection.cursor() as cursor:
            for block in blocks:
                product_id = block["product_id"].strip()
                if not product_id:
                    continue
                title, category, attributes = _product_metadata(block)
                cursor.execute(
                    """INSERT INTO products (id, title, category, attributes)
                       VALUES (%s, %s, %s, %s::jsonb)
                       ON CONFLICT (id) DO UPDATE SET title=EXCLUDED.title,
                         category=EXCLUDED.category, attributes=EXCLUDED.attributes""",
                    (product_id, title, category, json.dumps(attributes, ensure_ascii=False)),
                )
                for fact in block["facts"]:
                    if not isinstance(fact, Mapping):
                        continue
                    fact_id, label, value = (
                        fact.get("fact_id"),
                        fact.get("label"),
                        fact.get("value"),
                    )
                    if not all(isinstance(item, str) and item for item in (fact_id, label, value)):
                        continue
                    if not isinstance(fact_id, str) or not isinstance(label, str):
                        continue
                    rows.append((fact_id, product_id, f"{label}: {value}"))
            if rows:
                # Encode in one batch to avoid repeated model inference overhead.
                vectors = model.encode([row[2] for row in rows], normalize_embeddings=True)
                if any(len(vector) != EMBEDDING_DIMENSION for vector in vectors):
                    raise ValueError(
                        f"Encoder must return {EMBEDDING_DIMENSION}-dimensional vectors"
                    )
                cursor.executemany(
                    """INSERT INTO facts (fact_id, product_id, text, embedding)
                       VALUES (%s, %s, %s, %s)
                       ON CONFLICT (fact_id) DO UPDATE SET product_id=EXCLUDED.product_id,
                         text=EXCLUDED.text, embedding=EXCLUDED.embedding""",
                    [
                        (fid, pid, text, vector.tolist() if hasattr(vector, "tolist") else vector)
                        for (fid, pid, text), vector in zip(rows, vectors, strict=True)
                    ],
                )
    return len(rows)


def get_facts(
    product_id: str,
    question: str,
    k: int = 5,
    *,
    database_url: str | None = None,
    encoder: Any | None = None,
) -> list[dict[str, Any]]:
    """Return up to k product facts ranked by cosine similarity to the question.

    Results include fact IDs for citations, fact text, and cosine similarity.
    Unknown products and non-positive limits produce an empty list.
    """
    if k <= 0:
        return []
    with _connect(database_url) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT EXISTS (SELECT 1 FROM products WHERE id=%s)", (product_id,))
            if not cursor.fetchone()[0]:
                return []
            model = encoder or _load_encoder()
            vector = model.encode([question], normalize_embeddings=True)[0]
            # pgvector's <=> operator is cosine distance; smaller values rank first.
            cursor.execute(
                """SELECT f.fact_id, f.text, 1 - (f.embedding <=> %s) AS similarity
                   FROM facts f JOIN products p ON p.id=f.product_id
                   WHERE p.id=%s ORDER BY f.embedding <=> %s LIMIT %s""",
                (
                    vector.tolist() if hasattr(vector, "tolist") else vector,
                    product_id,
                    vector.tolist() if hasattr(vector, "tolist") else vector,
                    k,
                ),
            )
            return [
                {"fact_id": row[0], "text": row[1], "similarity": float(row[2])}
                for row in cursor.fetchall()
            ]


def main() -> None:
    """Load the default fact-block file, honoring its optional environment override."""
    count = load_catalog(os.getenv("CATALOG_FACTS_PATH", str(DEFAULT_FACTS_PATH)))
    print(f"Loaded {count} catalog facts into Postgres.")


if __name__ == "__main__":
    main()
