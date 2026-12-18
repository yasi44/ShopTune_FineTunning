"""Docker-backed integration coverage for pgvector catalog retrieval."""

from __future__ import annotations

import secrets
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("psycopg")
pytest.importorskip("pgvector")
testcontainers = pytest.importorskip("testcontainers.core.container")


class _Encoder:
    """Small deterministic encoder that avoids downloading a model in integration tests."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> list[list[float]]:
        """Map red facts and other facts onto separate unit-vector directions."""
        vectors = []
        for text in texts:
            vector = [0.0] * 384
            vector[0 if "red" in text.lower() else 1] = 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture(scope="module")
def postgres_url():
    """Start disposable pgvector, skipping when Docker or its daemon is unavailable."""
    if not shutil.which("docker"):
        pytest.skip("Docker is not installed")
    probe = subprocess.run(
        ["docker", "info"], capture_output=True, text=True, check=False, timeout=10
    )
    if probe.returncode:
        pytest.skip("Docker daemon is unavailable")

    import psycopg
    from testcontainers.core.container import DockerContainer

    # Use short-lived random credentials so integration-test source has no fixed password.
    username = f"test_{secrets.token_hex(8)}"
    password = secrets.token_urlsafe(24)

    try:
        container = (
            DockerContainer("pgvector/pgvector:pg16")
            .with_env("POSTGRES_DB", "testdb")
            .with_env("POSTGRES_USER", username)
            .with_env("POSTGRES_PASSWORD", password)
        )
        container.with_exposed_ports(5432)
        container.start()
    except Exception as error:
        pytest.skip(f"Docker could not start a Postgres container: {error}")
    try:
        # Poll readiness because the image may take a few seconds to initialize.
        import time

        from pgvector.psycopg import register_vector

        # Keyword connection fields avoid embedding credentials in a URL.
        connection_info = psycopg.conninfo.make_conninfo(
            host=container.get_container_host_ip(),
            port=container.get_exposed_port(5432),
            dbname="testdb",
            user=username,
            password=password,
        )
        for _ in range(30):
            try:
                connection = psycopg.connect(connection_info)
                break
            except psycopg.OperationalError:
                time.sleep(1)
        else:
            pytest.skip("Postgres container did not become ready")
        with connection:
            with connection.cursor() as cursor:
                # Mirror the production schema so this test exercises real vector SQL.
                cursor.execute("CREATE EXTENSION vector")
                cursor.execute(
                    """CREATE TABLE products (
                        id TEXT PRIMARY KEY, title TEXT NOT NULL DEFAULT '',
                        category TEXT NOT NULL DEFAULT '',
                        attributes JSONB NOT NULL DEFAULT '{}'::jsonb
                    )"""
                )
                cursor.execute(
                    """CREATE TABLE facts (
                        fact_id TEXT PRIMARY KEY, product_id TEXT NOT NULL
                            REFERENCES products(id) ON DELETE CASCADE,
                        text TEXT NOT NULL, embedding vector(384) NOT NULL
                    )"""
                )
                cursor.execute(
                    """CREATE INDEX facts_embedding_hnsw
                        ON facts USING hnsw (embedding vector_cosine_ops)"""
                )
        register_vector(connection)
        connection.close()
        yield connection_info
    finally:
        container.stop()


def test_load_and_search_facts_and_unknown_product(tmp_path: Path, postgres_url: str) -> None:
    """Check ingestion, nearest-fact ordering, and the unknown-product contract."""
    from shoptune.api.retrieval import get_facts, load_catalog

    facts_file = tmp_path / "facts.jsonl"
    facts_file.write_text(
        '{"product_id":"p1","facts":[{"fact_id":"f-red","label":"color",'
        '"value":"red"},{"fact_id":"f-blue","label":"color","value":"blue"}]}'
        "\n",
        encoding="utf-8",
    )
    encoder = _Encoder()

    assert load_catalog(facts_file, postgres_url, encoder=encoder) == 2
    results = get_facts("p1", "red color", 1, database_url=postgres_url, encoder=encoder)
    assert [fact["fact_id"] for fact in results] == ["f-red"]
    assert get_facts("missing", "red color", 5, database_url=postgres_url, encoder=encoder) == []
