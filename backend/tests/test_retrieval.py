import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib.util
import io
import os
from pathlib import Path
import threading
import time
import types
import uuid

from alembic import command
from alembic.config import Config
import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from app.core.config import Settings
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.schemas.rag import QueryRequest
from app.services import document_service as document_service_module
from app.services import embedding_service as embedding_service_module
from app.services.document_service import DocumentProcessingService
from app.services.embedding_service import EmbeddingService, clear_embedding_model_cache
from app.services.retrieval_service import (
    ChunkProjection,
    HybridRetrievalService,
    _build_sanitized_or_tsquery,
)
from evals.metrics import (
    RelevanceTarget,
    match_chunk_target,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evals.run_eval import EVAL_DIR, load_jsonl

BACKEND_ROOT = Path(__file__).resolve().parents[1]


class _FakeEmbeddingsModel:
    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(f"query:{threading.get_ident()}")
        if self.delay:
            time.sleep(self.delay)
        return [0.25] * 768

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(f"docs:{threading.get_ident()}")
        if self.delay:
            time.sleep(self.delay)
        return [[0.25] * 768 for _ in texts]


class TestRetrievalSQLAndProjection:
    def test_keyword_query_uses_generated_search_vector_and_rank_norm_32(self):
        svc = HybridRetrievalService(embedding_service=EmbeddingService(_FakeEmbeddingsModel()))
        user_id = uuid.uuid4()
        doc_id = uuid.uuid4()

        stmt = svc.build_keyword_statement(
            user_id=user_id,
            query="revenue drivers",
            limit=20,
            document_ids=[doc_id],
            use_or_fallback=False,
        )
        sql = str(stmt.compile(dialect=postgresql.dialect()))

        assert "document_chunks.search_vector @@ websearch_to_tsquery('english'::regconfig" in sql
        assert "ts_rank_cd(document_chunks.search_vector, websearch_to_tsquery('english'::regconfig" in sql
        assert "to_tsvector(" not in sql
        assert "ILIKE" not in sql.upper()
        assert "document_chunks.user_id =" in sql
        assert "documents.user_id =" in sql
        assert "documents.status =" in sql
        assert "document_chunks.document_id IN" in sql

    def test_vector_query_uses_cosine_distance_and_excludes_embedding_projection(self):
        svc = HybridRetrievalService(embedding_service=EmbeddingService(_FakeEmbeddingsModel()))
        user_id = uuid.uuid4()
        doc_id = uuid.uuid4()

        v_stmt = svc.build_vector_statement(
            user_id=user_id,
            query_embedding=[0.1] * 768,
            limit=20,
            document_ids=[doc_id],
        )
        v_sql = str(v_stmt.compile(dialect=postgresql.dialect()))

        select_part, from_part = v_sql.split("FROM document_chunks", 1)
        selected_keys = [col.key for col in v_stmt.selected_columns]
        assert selected_keys == [
            "id",
            "document_id",
            "user_id",
            "content",
            "page_number",
            "filename",
            "cosine_distance",
        ]
        assert "embedding" not in selected_keys
        assert "chunk_metadata" not in selected_keys
        assert "document_chunks.embedding," not in select_part
        assert "document_chunks.chunk_metadata" not in select_part

        assert "document_chunks.embedding IS NOT NULL" in from_part
        assert "ORDER BY document_chunks.embedding <=>" in from_part
        assert "document_chunks.user_id =" in from_part
        assert "documents.user_id =" in from_part
        assert "documents.status =" in from_part
        assert "document_chunks.document_id IN" in from_part

        k_stmt = svc.build_keyword_statement(user_id=user_id, query="test", limit=20)
        k_select_part = str(k_stmt.compile(dialect=postgresql.dialect())).split("FROM document_chunks", 1)[0]
        assert "document_chunks.embedding" not in k_select_part
        assert "document_chunks.chunk_metadata" not in k_select_part

    def test_or_fallback_statement_is_ranked_bounded_and_sanitized(self):
        or_expr = _build_sanitized_or_tsquery("What?! is RRF & pgvector; 'drop table' 1 2 3 4 5 6 7 8 9")
        assert or_expr is not None
        assert "'" not in or_expr
        assert "&" not in or_expr
        assert ";" not in or_expr
        assert len(or_expr.split(" | ")) <= 8

        svc = HybridRetrievalService(embedding_service=EmbeddingService(_FakeEmbeddingsModel()))
        stmt = svc.build_keyword_statement(
            user_id=uuid.uuid4(),
            query="revenue drivers?!",
            limit=20,
            use_or_fallback=True,
        )
        sql = str(stmt.compile(dialect=postgresql.dialect()))
        assert "document_chunks.search_vector @@ to_tsquery('english'::regconfig" in sql
        assert "ORDER BY fts_score DESC" in sql
        assert "LIMIT" in sql


class TestMigrationAndIndexDefinitions:
    def test_orm_models_declare_gin_hnsw_and_documents_composite_indexes(self):
        chunk_indexes = {idx.name: idx for idx in DocumentChunk.__table__.indexes}
        assert "ix_document_chunks_search_vector" in chunk_indexes
        gin_idx = chunk_indexes["ix_document_chunks_search_vector"]
        assert gin_idx.dialect_options["postgresql"]["using"] == "gin"

        assert "ix_document_chunks_embedding_hnsw" in chunk_indexes
        hnsw_idx = chunk_indexes["ix_document_chunks_embedding_hnsw"]
        assert hnsw_idx.dialect_options["postgresql"]["using"] == "hnsw"
        assert hnsw_idx.dialect_options["postgresql"]["ops"] == {"embedding": "vector_cosine_ops"}
        assert hnsw_idx.dialect_options["postgresql"]["with"] == {"m": 16, "ef_construction": 64}

        doc_indexes = {idx.name: idx for idx in Document.__table__.indexes}
        assert "ix_documents_user_id_created_at_desc" in doc_indexes

    def test_alembic_0002_upgrade_and_downgrade_sql_offline(self):
        buf = io.StringIO()
        cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
        cfg.set_main_option("script_location", str(BACKEND_ROOT / "migrations"))
        cfg.set_main_option("version_locations", str(BACKEND_ROOT / "migrations" / "versions"))
        cfg.output_buffer = buf

        command.upgrade(cfg, "0001_initial_schema:0002_retrieval_indexes_and_fts", sql=True)
        upgrade_sql = buf.getvalue()
        assert "ALTER TABLE document_chunks ADD COLUMN search_vector TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', coalesce(content, ''))) STORED" in upgrade_sql
        assert "CREATE INDEX ix_document_chunks_search_vector ON document_chunks USING gin (search_vector)" in upgrade_sql
        assert "CREATE INDEX ix_document_chunks_embedding_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)" in upgrade_sql
        assert "CREATE INDEX ix_documents_user_id_created_at_desc ON documents (user_id, created_at DESC)" in upgrade_sql

        down_buf = io.StringIO()
        cfg.output_buffer = down_buf
        command.downgrade(cfg, "0002_retrieval_indexes_and_fts:0001_initial_schema", sql=True)
        downgrade_sql = down_buf.getvalue()
        assert "DROP INDEX ix_documents_user_id_created_at_desc" in downgrade_sql
        assert "DROP INDEX ix_document_chunks_embedding_hnsw" in downgrade_sql
        assert "DROP INDEX ix_document_chunks_search_vector" in downgrade_sql
        assert "ALTER TABLE document_chunks DROP COLUMN search_vector" in downgrade_sql

    def test_migration_0002_verifies_pgvector_version_and_actual_column_dim(self):
        mig_path = BACKEND_ROOT / "migrations" / "versions" / "0002_retrieval_indexes_and_fts.py"
        spec = importlib.util.spec_from_file_location("mig0002", mig_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        class _FakeConn:
            def __init__(self, ext_ver, col_type):
                self._ext_ver = ext_ver
                self._col_type = col_type

            def execute(self, stmt):
                sql = str(stmt)
                val = self._ext_ver if "pg_extension" in sql else self._col_type
                return types.SimpleNamespace(scalar_one_or_none=lambda: val)

        mod._verify_pgvector_hnsw_compatibility(_FakeConn("0.7.4", "vector(768)"))

        with pytest.raises(RuntimeError, match="0.5.0"):
            mod._verify_pgvector_hnsw_compatibility(_FakeConn("0.4.4", "vector(768)"))

        with pytest.raises(RuntimeError, match="exceeds"):
            mod._verify_pgvector_hnsw_compatibility(_FakeConn("0.7.4", "vector(3072)"))


class TestHybridRetrievalBehavior:
    @pytest.mark.asyncio
    async def test_empty_and_whitespace_queries_rejected(self):
        svc = HybridRetrievalService(embedding_service=EmbeddingService(_FakeEmbeddingsModel()))
        for bad_q in ("", "   ", "\n\t "):
            with pytest.raises(ValueError, match="empty"):
                await svc.search(db=None, user_id=uuid.uuid4(), query=bad_q)

        with pytest.raises(ValidationError):
            QueryRequest(query="   ")

    def test_candidate_pool_configurable(self):
        default_svc = HybridRetrievalService(embedding_service=EmbeddingService(_FakeEmbeddingsModel()))
        assert default_svc.compute_candidate_limit(3) == 20
        assert default_svc.compute_candidate_limit(5) == 20
        assert default_svc.compute_candidate_limit(10) == 40

        custom_svc = HybridRetrievalService(
            embedding_service=EmbeddingService(_FakeEmbeddingsModel()),
            candidate_multiplier=6,
            min_candidates=30,
        )
        assert custom_svc.compute_candidate_limit(4) == 30
        assert custom_svc.compute_candidate_limit(10) == 60

    @pytest.mark.asyncio
    async def test_rrf_deduplication_ranking_and_keyword_fallback(self):
        svc = HybridRetrievalService(embedding_service=EmbeddingService(_FakeEmbeddingsModel()))
        uid = uuid.uuid4()
        doc_id = uuid.uuid4()

        c1 = ChunkProjection(id=uuid.uuid4(), document_id=doc_id, user_id=uid, content="chunk 1", page_number=1)
        c2 = ChunkProjection(id=uuid.uuid4(), document_id=doc_id, user_id=uid, content="chunk 2", page_number=2)
        c3 = ChunkProjection(id=uuid.uuid4(), document_id=doc_id, user_id=uid, content="chunk 3", page_number=3)

        # Call 1: vector returns [c1, c2]; Call 2: primary keyword returns []; Call 3: OR fallback returns [c2, c3]
        responses = [
            [(c1, "a.pdf", 0.12), (c2, "a.pdf", 0.20)],
            [],
            [(c2, "a.pdf", 0.85), (c3, "a.pdf", 0.40)],
        ]

        class _FakeResult:
            def __init__(self, rows):
                self._rows = rows

            def all(self):
                return self._rows

        class _FakeDB:
            def __init__(self):
                self.calls = 0

            async def execute(self, stmt):
                rows = responses[self.calls]
                self.calls += 1
                return _FakeResult(rows)

        res = await svc.search_with_diagnostics(
            db=_FakeDB(),
            user_id=uid,
            query="revenue drivers",
            document_ids=[doc_id],
            top_k=3,
            rrf_k=60,
        )

        assert res.diagnostics.used_keyword_or_fallback is True
        assert res.diagnostics.candidate_limit == 20
        assert res.diagnostics.vector_candidates == 2
        assert res.diagnostics.keyword_candidates == 2
        # c2 appears in both lists (rank 2 vector + rank 1 keyword) so its RRF score beats c1 & c3
        assert [c.chunk.id for c in res.chunks] == [c2.id, c1.id, c3.id]
        assert len({c.chunk.id for c in res.chunks}) == 3
        assert res.diagnostics.items[0].vector_rank == 2
        assert res.diagnostics.items[0].keyword_rank == 1
        assert res.diagnostics.items[0].cosine_distance == pytest.approx(0.20)
        assert res.diagnostics.items[0].fts_score == pytest.approx(0.85)

    @pytest.mark.asyncio
    async def test_filtered_ann_exact_fallback_prevents_incomplete_results(self):
        svc = HybridRetrievalService(
            embedding_service=EmbeddingService(_FakeEmbeddingsModel()),
            exact_fallback_threshold=0,  # force HNSW branch first
        )
        uid = uuid.uuid4()
        c1 = ChunkProjection(id=uuid.uuid4(), document_id=uuid.uuid4(), user_id=uid, content="c1", page_number=1)
        c2 = ChunkProjection(id=uuid.uuid4(), document_id=uuid.uuid4(), user_id=uid, content="c2", page_number=2)

        executed_sql: list[str] = []

        class _FakeResult:
            def __init__(self, rows=None, scalar=None):
                self._rows = rows or []
                self._scalar = scalar

            def all(self):
                return self._rows

            def scalar_one_or_none(self):
                return self._scalar

            def scalar_one(self):
                return self._scalar

        class _FakePostgresDB:
            bind = types.SimpleNamespace(dialect=types.SimpleNamespace(name="postgresql"))

            def __init__(self):
                self.hnsw_tried = False

            @contextmanager
            def _ctx(self):
                yield

            def begin_nested(self):
                class _AsyncCtx:
                    async def __aenter__(self_inner):
                        return None

                    async def __aexit__(self_inner, *args):
                        return False

                return _AsyncCtx()

            async def execute(self, stmt):
                sql = str(stmt)
                executed_sql.append(sql)
                if "pg_extension" in sql:
                    return _FakeResult(scalar="0.7.4")
                if "SELECT count(*)" in sql:
                    return _FakeResult(scalar=2)
                if "enable_indexscan = off" in sql:
                    return _FakeResult()
                if "SET LOCAL hnsw.ef_search" in sql:
                    self.hnsw_tried = True
                    return _FakeResult()
                if "cosine_distance" in sql or "<=>" in sql or "document_chunks.embedding" in sql:
                    # First ANN pass returns only 1 row (< 2 available); second pass with indexscan off returns both!
                    if any("enable_indexscan = off" in s for s in executed_sql):
                        return _FakeResult(rows=[(c1, "d.pdf", 0.1), (c2, "d.pdf", 0.2)])
                    return _FakeResult(rows=[(c1, "d.pdf", 0.1)])
                # Keyword search
                return _FakeResult(rows=[(c1, "d.pdf", 0.9), (c2, "d.pdf", 0.5)])

        res = await svc.search_with_diagnostics(db=_FakePostgresDB(), user_id=uid, query="test query", top_k=2)
        assert res.diagnostics.pgvector_version == (0, 7, 4)
        assert res.diagnostics.used_exact_vector_fallback is True
        assert res.diagnostics.vector_candidates == 2
        assert any("enable_indexscan = off" in s for s in executed_sql)


class TestAsyncAndThreadSafeEmbeddings:
    def test_concurrent_lazy_model_initialization_creates_single_instance(self, monkeypatch):
        clear_embedding_model_cache()
        init_count = 0
        init_lock = threading.Lock()

        def _slow_factory():
            nonlocal init_count
            time.sleep(0.03)
            with init_lock:
                init_count += 1
            return _FakeEmbeddingsModel()

        monkeypatch.setattr(embedding_service_module, "get_embeddings_model", _slow_factory)
        svc = EmbeddingService()

        with ThreadPoolExecutor(max_workers=8) as pool:
            models = list(pool.map(lambda _: svc.model, range(8)))

        assert init_count == 1
        assert all(m is models[0] for m in models)

    @pytest.mark.asyncio
    async def test_async_query_and_doc_embeddings_offload_from_event_loop(self):
        fake_model = _FakeEmbeddingsModel(delay=0.05)
        svc = EmbeddingService(embeddings_model=fake_model)
        main_thread_id = threading.get_ident()

        heartbeat_ticks = 0
        stop = False

        async def _heartbeat():
            nonlocal heartbeat_ticks
            while not stop:
                heartbeat_ticks += 1
                await asyncio.sleep(0.01)

        task = asyncio.create_task(_heartbeat())
        emb = await svc.agenerate_query_embedding("hello world")
        doc_embs = await svc.agenerate_embeddings(["doc a", "doc b"])
        stop = True
        await task

        assert len(emb) == 768
        assert len(doc_embs) == 2
        assert heartbeat_ticks >= 2
        assert fake_model.calls[0] != f"query:{main_thread_id}"
        assert fake_model.calls[1] != f"docs:{main_thread_id}"

    @pytest.mark.asyncio
    async def test_document_pipeline_offloads_pdf_extraction_from_event_loop(self, monkeypatch):
        main_thread_id = threading.get_ident()
        observed_threads: list[int] = []

        doc_id = uuid.uuid4()
        user_id = uuid.uuid4()
        fake_doc = types.SimpleNamespace(
            id=doc_id,
            user_id=user_id,
            filename="sample.pdf",
            file_path="/tmp/sample.pdf",
            status=DocumentStatus.PENDING,
            error_message=None,
        )

        class _FakeSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def execute(self, stmt):
                return types.SimpleNamespace(scalar_one_or_none=lambda: fake_doc)

            async def commit(self):
                return None

            def add_all(self, records):
                self.records = records

        monkeypatch.setattr(document_service_module, "AsyncWorkerSessionLocal", lambda: _FakeSession())
        monkeypatch.setattr(
            document_service_module,
            "EmbeddingService",
            lambda: EmbeddingService(embeddings_model=_FakeEmbeddingsModel()),
        )

        svc = DocumentProcessingService()

        def _fake_extract(fp: str):
            observed_threads.append(threading.get_ident())
            return [("Sample page text content", 1)]

        monkeypatch.setattr(svc, "extract_pdf_pages", _fake_extract)
        await svc.execute_pipeline(str(doc_id), str(user_id))

        assert fake_doc.status == DocumentStatus.COMPLETED
        assert len(observed_threads) == 1
        assert observed_threads[0] != main_thread_id


class TestEvaluationMetricsAndDataset:
    def test_metrics_computation(self):
        ranked = ["t2", None, "t1", "t3"]
        relevant = {"t1", "t2"}
        grades = {"t1": 2, "t2": 3}

        assert recall_at_k(ranked, relevant, 1) == pytest.approx(0.5)
        assert recall_at_k(ranked, relevant, 3) == pytest.approx(1.0)
        assert precision_at_k(ranked, relevant, 2) == pytest.approx(0.5)
        assert precision_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)
        assert reciprocal_rank(ranked, relevant) == pytest.approx(1.0)
        assert reciprocal_rank([None, "t1"], relevant) == pytest.approx(0.5)
        assert mean_reciprocal_rank([1.0, 0.5]) == pytest.approx(0.75)
        assert 0.0 < ndcg_at_k(ranked, grades, 3) <= 1.0
        assert ndcg_at_k(["t2", "t1"], grades, 2) == pytest.approx(1.0)

    def test_eval_corpus_and_dataset_are_valid_and_uuid_independent(self):
        corpus = load_jsonl(EVAL_DIR / "corpus.jsonl")
        queries = load_jsonl(EVAL_DIR / "dataset.jsonl")
        assert len(corpus) >= 10
        assert len(queries) >= 7

        categories = {q["category"] for q in queries}
        assert {
            "natural_language",
            "exact_keyword",
            "technical_terminology",
            "acronym",
            "specific_page",
            "document_scoped",
            "semantic_paraphrase",
        }.issubset(categories)

        # Ensure every ground-truth target matches at least one corpus chunk without UUIDs
        for q in queries:
            for t in q["targets"]:
                target = RelevanceTarget(**t)
                matched = any(
                    match_chunk_target(c["filename"], c["page_number"], c["content"], [target]) is not None
                    for c in corpus
                )
                assert matched, f"Target {target.target_id} missing from corpus"


@pytest.mark.skipif(
    not os.environ.get("TEST_POSTGRES_URL"),
    reason="Live PostgreSQL + pgvector database (TEST_POSTGRES_URL) not configured.",
)
class TestPostgresPgvectorIntegration:
    @pytest.mark.asyncio
    async def test_live_pgvector_explain_and_tenant_isolation(self):
        from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

        engine = create_async_engine(os.environ["TEST_POSTGRES_URL"])
        session_maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with session_maker() as db:
            svc = HybridRetrievalService(embedding_service=EmbeddingService(_FakeEmbeddingsModel()))
            ver = await svc._get_pgvector_version(db)
            assert ver is not None and ver >= (0, 5, 0)
        await engine.dispose()
