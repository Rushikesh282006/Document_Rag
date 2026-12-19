"""add generated search_vector FTS column, GIN, HNSW, and documents composite indexes

Revision ID: 0002_retrieval_indexes_and_fts
Revises: 0001_initial_schema
Create Date: 2026-12-19 21:35:00.000000

"""
import re
from typing import Sequence, Union

from alembic import context, op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0002_retrieval_indexes_and_fts"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

MIN_PGVECTOR_HNSW_VERSION = (0, 5, 0)
MAX_PGVECTOR_HNSW_DIMENSIONS = 2000


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    parts = re.findall(r"\d+", version_str or "")
    return tuple(int(p) for p in parts[:3]) if parts else (0, 0, 0)


def _verify_pgvector_hnsw_compatibility(bind: sa.engine.Connection) -> None:
    """Inspect live PostgreSQL pgvector version and actual embedding column dimension."""
    ext_version = bind.execute(
        sa.text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    ).scalar_one_or_none()
    if not ext_version:
        raise RuntimeError(
            "pgvector extension is not installed in PostgreSQL; cannot create HNSW index."
        )
    if _parse_version_tuple(str(ext_version)) < MIN_PGVECTOR_HNSW_VERSION:
        raise RuntimeError(
            f"pgvector extension version {ext_version} does not support HNSW indexes (requires >= 0.5.0)."
        )

    col_type = bind.execute(
        sa.text(
            """
            SELECT format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            JOIN pg_class c ON a.attrelid = c.oid
            JOIN pg_namespace n ON c.relnamespace = n.oid
            WHERE n.nspname = current_schema()
              AND c.relname = 'document_chunks'
              AND a.attname = 'embedding'
              AND NOT a.attisdropped
            """
        )
    ).scalar_one_or_none()
    if not col_type:
        raise RuntimeError("Column document_chunks.embedding not found.")

    match = re.match(r"^vector\((\d+)\)$", str(col_type).strip().lower())
    if not match:
        raise RuntimeError(
            f"document_chunks.embedding type '{col_type}' does not have a fixed vector dimension required for HNSW."
        )
    dim = int(match.group(1))
    if dim > MAX_PGVECTOR_HNSW_DIMENSIONS:
        raise RuntimeError(
            f"document_chunks.embedding dimension ({dim}) exceeds pgvector HNSW limit ({MAX_PGVECTOR_HNSW_DIMENSIONS})."
        )


def upgrade() -> None:
    # 1. Add generated stored tsvector column (automatically populates existing rows without data loss)
    op.add_column(
        "document_chunks",
        sa.Column(
            "search_vector",
            postgresql.TSVECTOR(),
            sa.Computed("to_tsvector('english', coalesce(content, ''))", persisted=True),
            nullable=True,
        ),
    )

    if context.is_offline_mode():
        op.create_index(
            "ix_document_chunks_search_vector",
            "document_chunks",
            ["search_vector"],
            unique=False,
            postgresql_using="gin",
        )
        op.create_index(
            "ix_document_chunks_embedding_hnsw",
            "document_chunks",
            ["embedding"],
            unique=False,
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        )
        op.create_index(
            "ix_documents_user_id_created_at_desc",
            "documents",
            ["user_id", sa.text("created_at DESC")],
            unique=False,
        )
        return

    # 2. Verify live pgvector version & actual column dimension before building HNSW
    _verify_pgvector_hnsw_compatibility(op.get_bind())

    # 3. Create indexes concurrently in an autocommit block to avoid write-locking existing tables
    with op.get_context().autocommit_block():
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_document_chunks_search_vector "
            "ON document_chunks USING gin (search_vector);"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_document_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops) "
            "WITH (m = 16, ef_construction = 64);"
        )
        op.execute(
            "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_documents_user_id_created_at_desc "
            "ON documents (user_id, created_at DESC);"
        )


def downgrade() -> None:
    if context.is_offline_mode():
        op.drop_index("ix_documents_user_id_created_at_desc", table_name="documents")
        op.drop_index("ix_document_chunks_embedding_hnsw", table_name="document_chunks")
        op.drop_index("ix_document_chunks_search_vector", table_name="document_chunks")
    else:
        with op.get_context().autocommit_block():
            op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_documents_user_id_created_at_desc;")
            op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_embedding_hnsw;")
            op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_search_vector;")

    op.drop_column("document_chunks", "search_vector")
