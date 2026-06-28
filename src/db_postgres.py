"""Reusable PostgreSQL connection & schema utilities."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema_postgres.sql"

load_dotenv(PROJECT_ROOT / ".env")


def get_postgres_url() -> str:
    """Build a SQLAlchemy PostgreSQL connection URL from environment variables."""
    host = os.getenv("PGHOST", "localhost")
    port = os.getenv("PGPORT", "5432")
    database = os.getenv("PGDATABASE", "voter_sentiment_india")
    user = os.getenv("PGUSER", "postgres")
    password = quote_plus(os.getenv("PGPASSWORD", ""))
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{database}"


def get_engine() -> Engine:
    """Create a SQLAlchemy engine for PostgreSQL."""
    return create_engine(get_postgres_url(), pool_pre_ping=True)


def test_connection() -> str:
    """Verify PostgreSQL connectivity and return the server version string."""
    engine = get_engine()
    with engine.connect() as conn:
        version = conn.execute(text("SELECT version();")).scalar_one()
    return str(version)


def init_schema(schema_path: Path = SCHEMA_PATH) -> None:
    """Execute the PostgreSQL DDL script to create all tables, indexes, and views."""
    sql = schema_path.read_text(encoding="utf-8")
    engine = get_engine()
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.execute(sql)
        raw_conn.commit()
    finally:
        raw_conn.close()


if __name__ == "__main__":
    print("Testing PostgreSQL connection...")
    print(test_connection())
