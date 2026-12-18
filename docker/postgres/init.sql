-- Enable pgvector before creating any columns or indexes that use vector types.
CREATE EXTENSION IF NOT EXISTS vector;

-- Keep searchable product metadata separate from its individual evidence facts.
CREATE TABLE IF NOT EXISTS products (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT '',
    attributes JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- BGE-small-en-v1.5 emits 384-dimensional vectors; one row stores one cited fact.
CREATE TABLE IF NOT EXISTS facts (
    fact_id TEXT PRIMARY KEY,
    product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    embedding vector(384) NOT NULL
);

-- HNSW accelerates cosine nearest-neighbour search; product_id narrows product lookups.
CREATE INDEX IF NOT EXISTS facts_embedding_hnsw
    ON facts USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS facts_product_id_idx ON facts (product_id);
