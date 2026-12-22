"""Reproducible PostgreSQL + pgvector retrieval benchmark across 10k, 50k, and 100k chunks.

Usage (from backend/):
    python -m benchmarks.benchmark_retrieval --sizes 10000 50000 100000 --queries 20

Requires a running PostgreSQL 16 + pgvector database configured via DATABASE_URL
(or --database-url) with Alembic migrations applied (`alembic upgrade head`).
"""
import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import asyncpg
import numpy as np
from pgvector.asyncpg import register_vector
from sqlalchemy import bindparam, delete, literal_column, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.core.security import get_password_hash
from app.models.document import Document, DocumentStatus
from app.models.user import User
from app.services.retrieval_service import HybridRetrievalService

BENCH_EMAIL_PREFIX = "bench-tenant-"
DEFAULT_VECTOR_DIM = settings.EMBEDDING_DIMENSION

# Uneven multi-tenant distribution: large (50%), medium (25%, 12%, 8%), small (4%, 1%)
TENANT_SHARES = [0.50, 0.25, 0.12, 0.08, 0.04, 0.01]
DOCS_PER_TENANT = [20, 10, 8, 5, 4, 2]

TOPIC_SNIPPETS = [
    "HNSW iterative_scan relaxed_order expands graph traversal under tenant selectivity filters",
    "Reciprocal Rank Fusion RRF with k=60 merges dense cosine similarity and lexical ranking",
    "PostgreSQL GIN index on generated search_vector accelerates rare SKU and technical lookup",
    "Zero-trust mTLS certificate verification and KMS key rotation protect multi-tenant data",
    "GPU INT8 quantization and PCIe Gen5 bandwidth reduce LLM token streaming latency",
    "Cloud enterprise ARR net dollar retention expanded across Fortune 500 accounts",
    "Celery worker queues coordinate Redis broker retries with strict TLS certificate validation",
    "FastEmbed BGE embeddings run off the asyncio event loop inside a bounded executor",
    "Row-level tenant isolation enforces user_id and document_id filtering across retrieval paths",
    "Database vacuum analyze updates pg_statistic histograms for accurate planner cost estimates",
]


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def _summarize_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    node: Dict[str, Any] = {
        "node_type": plan.get("Node Type", "Unknown"),
        "actual_rows": int(plan.get("Actual Rows", 0)),
        "actual_total_time_ms": round(float(plan.get("Actual Total Time", 0.0)), 3),
        "shared_hit": int(plan.get("Shared Hit Blocks", 0)),
        "shared_read": int(plan.get("Shared Read Blocks", 0)),
    }
    if plan.get("Relation Name"):
        node["relation"] = plan["Relation Name"]
    if plan.get("Index Name"):
        node["index_name"] = plan["Index Name"]
    loops = int(plan.get("Actual Loops", 1))
    if loops != 1:
        node["actual_loops"] = loops
    if plan.get("Rows Removed by Filter"):
        node["rows_removed_by_filter"] = int(plan["Rows Removed by Filter"])
    children = plan.get("Plans") or []
    if children:
        node["plans"] = [_summarize_plan(c) for c in children]
    return node


def _collect_plan_stats(plan: Dict[str, Any]) -> Tuple[List[str], int]:
    """Collect all Index Names and total leaf rows scanned on document_chunks."""
    indexes: List[str] = []
    scanned = 0

    def _walk(node: Dict[str, Any]) -> None:
        nonlocal scanned
        idx_name = node.get("Index Name")
        if idx_name and idx_name not in indexes:
            indexes.append(idx_name)
        node_type = node.get("Node Type", "")
        rel = node.get("Relation Name", "")
        if rel == "document_chunks" and node_type in (
            "Seq Scan",
            "Index Scan",
            "Index Only Scan",
            "Bitmap Heap Scan",
        ):
            loops = max(1, int(node.get("Actual Loops", 1)))
            scanned += (
                int(node.get("Actual Rows", 0))
                + int(node.get("Rows Removed by Filter", 0))
            ) * loops
        for child in node.get("Plans") or []:
            _walk(child)

    _walk(plan)
    return indexes, scanned


def _classify_plan(index_names: List[str], plan_summary: Dict[str, Any]) -> str:
    if "ix_document_chunks_embedding_hnsw" in index_names:
        return "hnsw_index_scan"
    if "ix_document_chunks_search_vector" in index_names:
        return "gin_bitmap_index_scan"
    if any(
        name.startswith("ix_document_chunks_")
        for name in index_names
    ):
        return "btree_filtered_scan"
    return "sequential_or_hash_scan"


async def _ensure_benchmark_tenants(
    db: AsyncSession, num_tenants: int
) -> List[uuid.UUID]:
    tenant_ids: List[uuid.UUID] = []
    for i in range(num_tenants):
        email = f"{BENCH_EMAIL_PREFIX}{i}@document-rag.local"
        user = (
            await db.execute(select(User).where(User.email == email))
        ).scalar_one_or_none()
        if user is None:
            user = User(
                id=uuid.uuid4(),
                email=email,
                hashed_password=get_password_hash("BenchOnlyNotForLogin!123"),
                is_active=True,
            )
            db.add(user)
            await db.flush()
        else:
            await db.execute(delete(Document).where(Document.user_id == user.id))
            await db.flush()
        tenant_ids.append(user.id)
    await db.commit()
    return tenant_ids


async def _seed_chunks_fast(
    db: AsyncSession,
    tenant_ids: List[uuid.UUID],
    total_chunks: int,
    dim: int,
    rng: np.random.Generator,
) -> Tuple[uuid.UUID, uuid.UUID, uuid.UUID, List[np.ndarray], float]:
    """Seed uneven multi-tenant documents & clustered vectors via asyncpg COPY."""
    t_seed_start = time.perf_counter()
    doc_ids_by_tenant: Dict[uuid.UUID, List[uuid.UUID]] = {tid: [] for tid in tenant_ids}

    for t_idx, tid in enumerate(tenant_ids):
        for d_idx in range(DOCS_PER_TENANT[t_idx]):
            doc = Document(
                id=uuid.uuid4(),
                user_id=tid,
                filename=f"bench_t{t_idx}_doc_{d_idx}.pdf",
                file_path=f"/bench/{tid}/bench_t{t_idx}_doc_{d_idx}.pdf",
                status=DocumentStatus.COMPLETED,
            )
            db.add(doc)
            doc_ids_by_tenant[tid].append(doc.id)
    await db.commit()

    # Build clustered centroids for realistic cosine distance distributions
    num_clusters = len(TOPIC_SNIPPETS)
    centroids = rng.normal(size=(num_clusters, dim)).astype(np.float32)
    centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-12)

    # Compute exact chunk counts per tenant (uneven sizes)
    tenant_counts = [int(round(total_chunks * share)) for share in TENANT_SHARES]
    tenant_counts[0] += total_chunks - sum(tenant_counts)

    tenant_schedule: List[int] = []
    for t_idx, count in enumerate(tenant_counts):
        tenant_schedule.extend([t_idx] * count)
    rng.shuffle(tenant_schedule)

    raw_dsn = (
        db.bind.url.render_as_string(hide_password=False).replace(
            "postgresql+asyncpg://", "postgresql://", 1
        )
    )
    asyncpg_conn = await asyncpg.connect(raw_dsn)
    try:
        await register_vector(asyncpg_conn)

        batch_size = 5000
        for start in range(0, total_chunks, batch_size):
            count = min(batch_size, total_chunks - start)
            cluster_ids = (np.arange(start, start + count) % num_clusters)
            noise = rng.normal(scale=0.18, size=(count, dim)).astype(np.float32)
            vecs = centroids[cluster_ids] + noise
            vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)

            copy_rows = []
            for idx in range(count):
                global_idx = start + idx
                t_idx = tenant_schedule[global_idx]
                tid = tenant_ids[t_idx]
                doc_list = doc_ids_by_tenant[tid]
                # Uneven document length within each tenant: first 2 docs get 40% of tenant chunks
                if len(doc_list) >= 3 and (global_idx % 10) < 4:
                    doc_id = doc_list[global_idx % 2]
                else:
                    doc_id = doc_list[global_idx % len(doc_list)]

                topic = TOPIC_SNIPPETS[int(cluster_ids[idx])]
                content = (
                    f"Document section {global_idx}: {topic}. "
                    f"Enterprise revenue latency compliance telemetry reference SKU-BENCH-{global_idx % 1000:04d} "
                    f"with multi-paragraph operational context for pgvector evaluation."
                )
                copy_rows.append(
                    (
                        uuid.uuid4(),
                        doc_id,
                        tid,
                        content,
                        (global_idx % 60) + 1,
                        vecs[idx],
                        json.dumps({"chunk_index": global_idx, "cluster": int(cluster_ids[idx])}),
                    )
                )

            await asyncpg_conn.copy_records_to_table(
                "document_chunks",
                records=copy_rows,
                columns=[
                    "id",
                    "document_id",
                    "user_id",
                    "content",
                    "page_number",
                    "embedding",
                    "chunk_metadata",
                ],
            )
    finally:
        await asyncpg_conn.close()

    await db.execute(text("ANALYZE documents;"))
    await db.execute(text("ANALYZE document_chunks;"))
    await db.commit()

    seed_seconds = round(time.perf_counter() - t_seed_start, 2)
    large_tenant = tenant_ids[0]
    small_tenant = tenant_ids[-1]
    # Selective smaller document inside large_tenant (not one of the first 2 mega-docs)
    selective_doc = doc_ids_by_tenant[large_tenant][-1]
    return large_tenant, small_tenant, selective_doc, list(centroids), seed_seconds


async def _run_explain_query(
    db: AsyncSession,
    sql_text: str,
    params: Dict[str, Any],
    session_gucs: List[str],
) -> Dict[str, Any]:
    async with db.begin_nested():
        for guc in session_gucs:
            await db.execute(text(guc))
        raw = (
            await db.execute(
                text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql_text}"), params
            )
        ).scalar_one()
    plan_root = raw[0]["Plan"]
    indexes, rows_scanned = _collect_plan_stats(plan_root)
    return {
        "execution_time_ms": float(raw[0].get("Execution Time", 0.0)),
        "planning_time_ms": float(raw[0].get("Planning Time", 0.0)),
        "shared_hit": int(plan_root.get("Shared Hit Blocks", 0)),
        "shared_read": int(plan_root.get("Shared Read Blocks", 0)),
        "rows_scanned": rows_scanned,
        "rows_returned": int(plan_root.get("Actual Rows", 0)),
        "indexes": indexes,
        "plan_summary": _summarize_plan(plan_root),
    }


class _StubEmbeddingService:
    """Returns pre-generated query vectors so DB benchmarks isolate PostgreSQL performance."""

    def __init__(self, vectors: List[List[float]]):
        self._vectors = vectors
        self._idx = 0

    async def agenerate_query_embedding(self, query: str) -> List[float]:
        vec = self._vectors[self._idx % len(self._vectors)]
        self._idx += 1
        return vec


async def benchmark_scale(
    session_maker: async_sessionmaker[AsyncSession],
    total_chunks: int,
    num_queries: int,
    dim: int,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + total_chunks)

    async with session_maker() as db:
        ext_ver = (
            await db.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
        ).scalar_one_or_none()
        tenant_ids = await _ensure_benchmark_tenants(db, num_tenants=len(TENANT_SHARES))
        (
            large_tenant,
            small_tenant,
            selective_doc,
            centroids,
            seed_seconds,
        ) = await _seed_chunks_fast(
            db, tenant_ids=tenant_ids, total_chunks=total_chunks, dim=dim, rng=rng
        )

        # Query vectors near cluster centroids
        query_vectors: List[List[float]] = []
        for i in range(num_queries):
            base = centroids[i % len(centroids)]
            qv = base + rng.normal(scale=0.08, size=(dim,)).astype(np.float32)
            qv /= max(float(np.linalg.norm(qv)), 1e-12)
            query_vectors.append(qv.tolist())

        # Exact retrieval uses the same +0.0 order expression as HybridRetrievalService
        vector_global_ann = """
            SELECT dc.id, dc.embedding <=> CAST(:qvec AS vector) AS cosine_distance
            FROM document_chunks dc
            WHERE dc.embedding IS NOT NULL
            ORDER BY dc.embedding <=> CAST(:qvec AS vector)
            LIMIT 20
        """
        vector_global_exact = """
            SELECT dc.id, dc.embedding <=> CAST(:qvec AS vector) AS cosine_distance
            FROM document_chunks dc
            WHERE dc.embedding IS NOT NULL
            ORDER BY (dc.embedding <=> CAST(:qvec AS vector)) + 0.0
            LIMIT 20
        """

        vector_tenant_ann = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   dc.embedding <=> CAST(:qvec AS vector) AS cosine_distance
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND dc.embedding IS NOT NULL
            ORDER BY dc.embedding <=> CAST(:qvec AS vector)
            LIMIT 20
        """
        vector_tenant_exact = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   dc.embedding <=> CAST(:qvec AS vector) AS cosine_distance
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND dc.embedding IS NOT NULL
            ORDER BY (dc.embedding <=> CAST(:qvec AS vector)) + 0.0
            LIMIT 20
        """

        vector_doc_ann = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   dc.embedding <=> CAST(:qvec AS vector) AS cosine_distance
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND dc.document_id = :doc_id AND dc.embedding IS NOT NULL
            ORDER BY dc.embedding <=> CAST(:qvec AS vector)
            LIMIT 20
        """
        vector_doc_exact = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   dc.embedding <=> CAST(:qvec AS vector) AS cosine_distance
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND dc.document_id = :doc_id AND dc.embedding IS NOT NULL
            ORDER BY (dc.embedding <=> CAST(:qvec AS vector)) + 0.0
            LIMIT 20
        """

        keyword_persisted = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   ts_rank_cd(dc.search_vector, websearch_to_tsquery('english'::regconfig, :q), 32) AS fts_score
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND dc.search_vector @@ websearch_to_tsquery('english'::regconfig, :q)
            ORDER BY fts_score DESC
            LIMIT 20
        """
        keyword_runtime = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   ts_rank_cd(to_tsvector('english'::regconfig, coalesce(dc.content, '')), websearch_to_tsquery('english'::regconfig, :q), 32) AS fts_score
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND to_tsvector('english'::regconfig, coalesce(dc.content, '')) @@ websearch_to_tsquery('english'::regconfig, :q)
            ORDER BY fts_score DESC
            LIMIT 20
        """

        has_iterative = (
            tuple(int(x) for x in str(ext_ver).split(".")[:2]) >= (0, 8)
            if ext_ver
            else False
        )
        hnsw_gucs = [f"SET LOCAL hnsw.ef_search = {int(settings.HNSW_EF_SEARCH)}"]
        if has_iterative:
            hnsw_gucs.append(
                f"SET LOCAL hnsw.iterative_scan = '{settings.HNSW_ITERATIVE_SCAN}'"
            )

        results: Dict[str, Any] = {
            "total_chunks": total_chunks,
            "seed_seconds": seed_seconds,
            "pgvector_extension": ext_ver,
            "hnsw_settings": {
                "m": 16,
                "ef_construction": 64,
                "ef_search": settings.HNSW_EF_SEARCH,
                "iterative_scan": settings.HNSW_ITERATIVE_SCAN if has_iterative else "unsupported",
            },
            "queries": num_queries,
            "benchmarks": {},
        }

        async def _measure_explain_group(
            name: str,
            sql_str: str,
            gucs: List[str],
            params_fn,
        ) -> None:
            exec_times: List[float] = []
            plan_times: List[float] = []
            hits: List[int] = []
            reads: List[int] = []
            scanned: List[int] = []
            returned: List[int] = []
            all_indexes: List[str] = []
            sample_plan: Dict[str, Any] = {}

            for i in range(num_queries):
                info = await _run_explain_query(db, sql_str, params_fn(i), gucs)
                exec_times.append(info["execution_time_ms"])
                plan_times.append(info["planning_time_ms"])
                hits.append(info["shared_hit"])
                reads.append(info["shared_read"])
                scanned.append(info["rows_scanned"])
                returned.append(info["rows_returned"])
                for idx in info["indexes"]:
                    if idx not in all_indexes:
                        all_indexes.append(idx)
                sample_plan = info["plan_summary"]

            exec_sorted = sorted(exec_times)
            strategy = _classify_plan(all_indexes, sample_plan)
            results["benchmarks"][name] = {
                "observed_strategy": strategy,
                "uses_hnsw_index": "ix_document_chunks_embedding_hnsw" in all_indexes,
                "uses_gin_index": "ix_document_chunks_search_vector" in all_indexes,
                "index_names_used": all_indexes,
                "execution_p50_ms": round(_percentile(exec_sorted, 50), 3),
                "execution_p95_ms": round(_percentile(exec_sorted, 95), 3),
                "execution_mean_ms": round(statistics.mean(exec_times), 3),
                "planning_mean_ms": round(statistics.mean(plan_times), 3),
                "avg_shared_hit_blocks": round(statistics.mean(hits), 1),
                "avg_shared_read_blocks": round(statistics.mean(reads), 1),
                "avg_rows_scanned": round(statistics.mean(scanned), 1),
                "avg_rows_returned": round(statistics.mean(returned), 1),
                "sample_explain_plan": sample_plan,
            }

        def _qvec_str(i: int) -> str:
            return "[" + ",".join(f"{x:.6f}" for x in query_vectors[i]) + "]"

        try:
            # 1. Vector benchmarks across 4 scopes (exact vs planner-chosen HNSW-eligible)
            await _measure_explain_group(
                "vector_global_exact",
                vector_global_exact,
                [],
                lambda i: {"qvec": _qvec_str(i)},
            )
            await _measure_explain_group(
                "vector_global_ann",
                vector_global_ann,
                hnsw_gucs,
                lambda i: {"qvec": _qvec_str(i)},
            )
            await _measure_explain_group(
                "vector_large_tenant_exact",
                vector_tenant_exact,
                [],
                lambda i: {"uid": str(large_tenant), "qvec": _qvec_str(i)},
            )
            await _measure_explain_group(
                "vector_large_tenant_ann",
                vector_tenant_ann,
                hnsw_gucs,
                lambda i: {"uid": str(large_tenant), "qvec": _qvec_str(i)},
            )
            await _measure_explain_group(
                "vector_small_tenant_exact",
                vector_tenant_exact,
                [],
                lambda i: {"uid": str(small_tenant), "qvec": _qvec_str(i)},
            )
            await _measure_explain_group(
                "vector_small_tenant_ann",
                vector_tenant_ann,
                hnsw_gucs,
                lambda i: {"uid": str(small_tenant), "qvec": _qvec_str(i)},
            )
            await _measure_explain_group(
                "vector_selective_doc_exact",
                vector_doc_exact,
                [],
                lambda i: {
                    "uid": str(large_tenant),
                    "doc_id": str(selective_doc),
                    "qvec": _qvec_str(i),
                },
            )
            await _measure_explain_group(
                "vector_selective_doc_ann",
                vector_doc_ann,
                hnsw_gucs,
                lambda i: {
                    "uid": str(large_tenant),
                    "doc_id": str(selective_doc),
                    "qvec": _qvec_str(i),
                },
            )

            # 2. Recall@5 and Recall@10 (planner-chosen ANN vs exact +0.0 baseline)
            for scope_label, exact_sql, ann_sql, param_fn in (
                ("global", vector_global_exact, vector_global_ann, lambda i: {"qvec": _qvec_str(i)}),
                ("large_tenant", vector_tenant_exact, vector_tenant_ann, lambda i: {"uid": str(large_tenant), "qvec": _qvec_str(i)}),
                ("small_tenant", vector_tenant_exact, vector_tenant_ann, lambda i: {"uid": str(small_tenant), "qvec": _qvec_str(i)}),
                ("selective_doc", vector_doc_exact, vector_doc_ann, lambda i: {"uid": str(large_tenant), "doc_id": str(selective_doc), "qvec": _qvec_str(i)}),
            ):
                r5_list: List[float] = []
                r10_list: List[float] = []
                for i in range(num_queries):
                    params = param_fn(i)
                    exact_ids = [
                        r[0] for r in (await db.execute(text(exact_sql), params)).all()
                    ]
                    async with db.begin_nested():
                        for g in hnsw_gucs:
                            await db.execute(text(g))
                        ann_ids = [
                            r[0] for r in (await db.execute(text(ann_sql), params)).all()
                        ]
                    if exact_ids[:5]:
                        r5_list.append(len(set(exact_ids[:5]) & set(ann_ids[:5])) / len(exact_ids[:5]))
                    if exact_ids[:10]:
                        r10_list.append(len(set(exact_ids[:10]) & set(ann_ids[:10])) / len(exact_ids[:10]))
                results["benchmarks"][f"recall_{scope_label}"] = {
                    "recall_at_5": round(statistics.mean(r5_list), 4) if r5_list else 0.0,
                    "recall_at_10": round(statistics.mean(r10_list), 4) if r10_list else 0.0,
                }

            # 3. Keyword / FTS: rare selective SKU queries vs common repeated terms (identical websearch_to_tsquery semantics)
            rare_queries = [f"SKU-BENCH-{i * 7 % 1000:04d}" for i in range(num_queries)]
            common_queries = ["enterprise revenue latency", "compliance pgvector"]

            await _measure_explain_group(
                "keyword_rare_runtime_tsvector",
                keyword_runtime,
                [],
                lambda i: {"uid": str(large_tenant), "q": rare_queries[i]},
            )
            await _measure_explain_group(
                "keyword_rare_persisted_search_vector",
                keyword_persisted,
                [],
                lambda i: {"uid": str(large_tenant), "q": rare_queries[i]},
            )
            await _measure_explain_group(
                "keyword_common_runtime_tsvector",
                keyword_runtime,
                [],
                lambda i: {"uid": str(large_tenant), "q": common_queries[i % len(common_queries)]},
            )
            await _measure_explain_group(
                "keyword_common_persisted_search_vector",
                keyword_persisted,
                [],
                lambda i: {"uid": str(large_tenant), "q": common_queries[i % len(common_queries)]},
            )

            # 4. Inspect HybridRetrievalService SQLAlchemy compiled plans on large_tenant
            hybrid_svc = HybridRetrievalService(
                embedding_service=_StubEmbeddingService(query_vectors)
            )
            orm_vec_stmt = hybrid_svc.build_vector_statement(
                user_id=large_tenant,
                query_embedding=query_vectors[0],
                limit=20,
                use_exact=False,
            )
            compiled_orm_vec = orm_vec_stmt.compile(
                dialect=postgresql.dialect(),
                compile_kwargs={"literal_binds": True},
            )
            orm_vec_info = await _run_explain_query(db, str(compiled_orm_vec), {}, hnsw_gucs)
            results["benchmarks"]["hybrid_orm_vector_explain_sample"] = {
                "observed_strategy": _classify_plan(orm_vec_info["indexes"], orm_vec_info["plan_summary"]),
                "index_names_used": orm_vec_info["indexes"],
                "execution_time_ms": round(orm_vec_info["execution_time_ms"], 3),
                "rows_scanned": orm_vec_info["rows_scanned"],
                "plan_summary": orm_vec_info["plan_summary"],
            }

            orm_kw_stmt = hybrid_svc.build_keyword_statement(
                user_id=large_tenant,
                query="HNSW iterative_scan relaxed_order",
                limit=20,
                use_or_fallback=False,
            )
            compiled_orm_kw = orm_kw_stmt.compile(
                dialect=postgresql.dialect(),
                compile_kwargs={"literal_binds": True},
            )
            orm_kw_info = await _run_explain_query(db, str(compiled_orm_kw), {}, [])
            results["benchmarks"]["hybrid_orm_keyword_topic_explain_sample"] = {
                "observed_strategy": _classify_plan(orm_kw_info["indexes"], orm_kw_info["plan_summary"]),
                "index_names_used": orm_kw_info["indexes"],
                "execution_time_ms": round(orm_kw_info["execution_time_ms"], 3),
                "rows_scanned": orm_kw_info["rows_scanned"],
                "plan_summary": orm_kw_info["plan_summary"],
            }

            # 5. End-to-end HybridRetrievalService stage-by-stage timing breakdown (stubbed embedding)
            hybrid_specs = (
                ("hybrid_large_tenant_rare", large_tenant, None, lambda i: rare_queries[i]),
                ("hybrid_large_tenant_common", large_tenant, None, lambda i: common_queries[i % len(common_queries)]),
                ("hybrid_large_tenant_mixed", large_tenant, None, lambda i: rare_queries[i] if i % 2 == 0 else "HNSW iterative_scan relaxed_order"),
                ("hybrid_small_tenant", small_tenant, None, lambda i: rare_queries[i] if i % 2 == 0 else "HNSW iterative_scan relaxed_order"),
                ("hybrid_selective_doc", large_tenant, [selective_doc], lambda i: rare_queries[i] if i % 2 == 0 else "HNSW iterative_scan relaxed_order"),
            )
            for label, uid_val, scoped_docs, q_fn in hybrid_specs:
                latencies: List[float] = []
                stage_samples: Dict[str, List[float]] = {}
                exact_fallbacks = 0
                or_fallbacks = 0
                for i in range(num_queries):
                    t0 = time.perf_counter()
                    res = await hybrid_svc.search_with_diagnostics(
                        db=db,
                        user_id=uid_val,
                        query=q_fn(i),
                        document_ids=scoped_docs,
                        top_k=5,
                    )
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                    if res.diagnostics.used_exact_vector_fallback:
                        exact_fallbacks += 1
                    if res.diagnostics.used_keyword_or_fallback:
                        or_fallbacks += 1
                    for k_stage, v_ms in res.diagnostics.timings_ms.items():
                        stage_samples.setdefault(k_stage, []).append(v_ms)
                lat_sorted = sorted(latencies)
                stage_summary: Dict[str, Dict[str, float]] = {}
                for k_stage, vals in sorted(stage_samples.items()):
                    s_vals = sorted(vals)
                    stage_summary[k_stage] = {
                        "p50_ms": round(_percentile(s_vals, 50), 3),
                        "p95_ms": round(_percentile(s_vals, 95), 3),
                    }
                results["benchmarks"][label] = {
                    "embedding_mode": "stub_precomputed_0ms",
                    "p50_ms": round(_percentile(lat_sorted, 50), 3),
                    "p95_ms": round(_percentile(lat_sorted, 95), 3),
                    "mean_ms": round(statistics.mean(latencies), 3),
                    "exact_fallback_queries": exact_fallbacks,
                    "or_fallback_queries": or_fallbacks,
                    "stage_breakdown_ms": stage_summary,
                }
            return results
        finally:
            await db.rollback()
            for tid in tenant_ids:
                await db.execute(delete(User).where(User.id == tid))
            await db.commit()


async def _investigate_prepared_plans_at_scale(
    session_maker: async_sessionmaker[AsyncSession],
    total_chunks: int,
    num_queries: int,
    dim: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare PostgreSQL prepared plans (auto vs force_custom_plan, separate vs shared binds)."""
    rng = np.random.default_rng(seed + total_chunks)
    async with session_maker() as db:
        ext_ver = (
            await db.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
        ).scalar_one_or_none()
        tenant_ids = await _ensure_benchmark_tenants(db, num_tenants=len(TENANT_SHARES))
        (
            large_tenant,
            small_tenant,
            selective_doc,
            centroids,
            seed_seconds,
        ) = await _seed_chunks_fast(
            db, tenant_ids=tenant_ids, total_chunks=total_chunks, dim=dim, rng=rng
        )

        query_vectors: List[List[float]] = []
        for i in range(max(num_queries, 20)):
            base = centroids[i % len(centroids)]
            qv = base + rng.normal(scale=0.08, size=(dim,)).astype(np.float32)
            qv /= max(float(np.linalg.norm(qv)), 1e-12)
            query_vectors.append(qv.tolist())

        svc = HybridRetrievalService(
            embedding_service=_StubEmbeddingService(query_vectors)
        )
        has_iterative = (
            tuple(int(x) for x in str(ext_ver).split(".")[:2]) >= (0, 8)
            if ext_ver
            else False
        )
        base_gucs = [f"SET LOCAL hnsw.ef_search = {int(settings.HNSW_EF_SEARCH)}"]
        if has_iterative:
            base_gucs.append(
                f"SET LOCAL hnsw.iterative_scan = '{settings.HNSW_ITERATIVE_SCAN}'"
            )

        def _build_shared_stmt(uid: uuid.UUID, qvec: List[float], doc_ids: Optional[List[uuid.UUID]], use_exact: bool = False):
            from app.models.document import Document, DocumentChunk, DocumentStatus
            u_param = bindparam("tenant_user_id", value=uid)
            qv_param = bindparam(
                "query_vector", value=qvec, type_=DocumentChunk.embedding.type
            )
            vec_dist = DocumentChunk.embedding.cosine_distance(qv_param)
            order_expr = vec_dist + 0.0 if use_exact else vec_dist
            filters = [
                DocumentChunk.user_id == u_param,
                Document.user_id == u_param,
                Document.status == literal_column(f"'{DocumentStatus.COMPLETED.value}'::document_status"),
                DocumentChunk.embedding.isnot(None),
            ]
            if doc_ids is not None:
                filters.append(DocumentChunk.document_id.in_(doc_ids))
            return (
                select(
                    DocumentChunk.id,
                    DocumentChunk.document_id,
                    DocumentChunk.user_id,
                    DocumentChunk.content,
                    DocumentChunk.page_number,
                    Document.filename,
                    vec_dist.label("cosine_distance"),
                )
                .join(Document, DocumentChunk.document_id == Document.id)
                .where(*filters)
                .order_by(order_expr)
                .limit(literal_column("20"))
            )

        report: Dict[str, Any] = {
            "total_chunks": total_chunks,
            "seed_seconds": seed_seconds,
            "pgvector_extension": ext_ver,
            "variants": {},
        }

        try:
            scopes = (
                ("large_tenant", large_tenant, None),
                ("small_tenant", small_tenant, None),
                ("selective_doc", large_tenant, [selective_doc]),
            )
            variants = (
                ("current_auto", False, False),
                ("current_force_custom", False, True),
                ("shared_uid_literal_status_auto", True, False),
                ("shared_uid_literal_status_force_custom", True, True),
            )
            raw_db_url = db.bind.url.render_as_string(hide_password=False)
            for v_name, use_shared, force_custom in variants:
                report["variants"][v_name] = {}
                for scope_name, uid_val, doc_ids in scopes:
                    # Fresh NullPool connection per (variant, scope) so asyncpg statement cache
                    # and PostgreSQL custom/generic plan counters start completely isolated.
                    iso_engine = create_async_engine(raw_db_url, echo=False, poolclass=NullPool)
                    iso_maker = async_sessionmaker(iso_engine, class_=AsyncSession, expire_on_commit=False)
                    try:
                        async with iso_maker() as vdb:
                            latencies: List[float] = []
                            r5_list: List[float] = []
                            r10_list: List[float] = []
                            custom_plan_sample: Optional[Dict[str, Any]] = None
                            post_warmup_plan_sample: Optional[Dict[str, Any]] = None
                            last_stmt_name: Optional[str] = None
                            gucs = list(base_gucs)
                            if force_custom:
                                gucs.append("SET LOCAL plan_cache_mode = 'force_custom_plan'")

                            scope_filter = (
                                "AND statement LIKE '%document_id IN%' "
                                if doc_ids
                                else "AND statement NOT LIKE '%document_id IN%' "
                            )

                            for i in range(num_queries):
                                qv = query_vectors[i % len(query_vectors)]
                                stmt = (
                                    _build_shared_stmt(uid_val, qv, doc_ids, use_exact=False)
                                    if use_shared
                                    else svc.build_vector_statement(
                                        user_id=uid_val,
                                        query_embedding=qv,
                                        limit=20,
                                        document_ids=doc_ids,
                                        use_exact=False,
                                    )
                                )
                                async with vdb.begin_nested():
                                    for g in gucs:
                                        await vdb.execute(text(g))
                                    t0 = time.perf_counter()
                                    rows = list((await vdb.execute(stmt)).all())
                                    latencies.append((time.perf_counter() - t0) * 1000.0)

                                if i in (0, 7):
                                    ps_rows = (
                                        await vdb.execute(
                                            text(
                                                "SELECT name, generic_plans, custom_plans, parameter_types::text "
                                                "FROM pg_prepared_statements "
                                                "WHERE statement LIKE 'SELECT document_chunks.id%' "
                                                "AND statement NOT LIKE '%pg_prepared_statements%' "
                                                "AND statement NOT LIKE '%ORDER BY (%' "
                                                + scope_filter
                                                + "ORDER BY prepare_time DESC LIMIT 1"
                                            )
                                        )
                                    ).all()
                                    if ps_rows:
                                        stmt_name, g_cnt, c_cnt, p_types = ps_rows[0]
                                        last_stmt_name = stmt_name
                                        qvec_lit = "[" + ",".join(f"{x:.6f}" for x in qv) + "]"
                                        pt_list = [p.strip() for p in p_types.strip("{}").split(",") if p.strip()]
                                        uuid_expected_for_tenant = 1 if use_shared else 2
                                        uuid_seen = 0
                                        args_parts: List[str] = []
                                        for pt in pt_list:
                                            if pt == "vector":
                                                args_parts.append(f"'{qvec_lit}'::vector")
                                            elif pt == "uuid":
                                                val = (
                                                    doc_ids[0]
                                                    if (doc_ids and uuid_seen >= uuid_expected_for_tenant)
                                                    else uid_val
                                                )
                                                uuid_seen += 1
                                                args_parts.append(f"'{val}'::uuid")
                                            elif "status" in pt:
                                                args_parts.append(f"'COMPLETED'::{pt}")
                                        args_sql = ", ".join(args_parts)
                                        async with vdb.begin_nested():
                                            for g in gucs:
                                                await vdb.execute(text(g))
                                            raw_plan = (
                                                await vdb.execute(
                                                    text(
                                                        f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) EXECUTE {stmt_name}({args_sql})"
                                                    )
                                                )
                                            ).scalar_one()
                                        p_root = raw_plan[0]["Plan"]
                                        idxs, scanned = _collect_plan_stats(p_root)
                                        snap = {
                                            "iteration": i + 1,
                                            "pg_generic_plans": int(g_cnt),
                                            "pg_custom_plans": int(c_cnt),
                                            "parameter_types": p_types,
                                            "observed_strategy": _classify_plan(idxs, p_root),
                                            "index_names_used": idxs,
                                            "execution_time_ms": round(float(raw_plan[0].get("Execution Time", 0.0)), 3),
                                            "shared_hit": int(p_root.get("Shared Hit Blocks", 0)),
                                            "shared_read": int(p_root.get("Shared Read Blocks", 0)),
                                            "rows_scanned": scanned,
                                            "rows_returned": int(p_root.get("Actual Rows", 0)),
                                            "plan_summary": _summarize_plan(p_root),
                                        }
                                        if i == 0:
                                            custom_plan_sample = snap
                                        else:
                                            post_warmup_plan_sample = snap

                                exact_stmt = (
                                    _build_shared_stmt(uid_val, qv, doc_ids, use_exact=True)
                                    if use_shared
                                    else svc.build_vector_statement(
                                        user_id=uid_val,
                                        query_embedding=qv,
                                        limit=20,
                                        document_ids=doc_ids,
                                        use_exact=True,
                                    )
                                )
                                exact_ids = [r[0] for r in (await vdb.execute(exact_stmt)).all()]
                                ann_ids = [r[0] for r in rows]
                                if exact_ids[:5]:
                                    r5_list.append(len(set(exact_ids[:5]) & set(ann_ids[:5])) / len(exact_ids[:5]))
                                if exact_ids[:10]:
                                    r10_list.append(len(set(exact_ids[:10]) & set(ann_ids[:10])) / len(exact_ids[:10]))

                            ps_final = (
                                await vdb.execute(
                                    text(
                                        "SELECT name, generic_plans, custom_plans "
                                        "FROM pg_prepared_statements "
                                        "WHERE name = :n"
                                    ),
                                    {"n": last_stmt_name or ""},
                                )
                            ).all()
                            s_lat = sorted(latencies)
                            report["variants"][v_name][scope_name] = {
                                "p50_ms": round(_percentile(s_lat, 50), 3),
                                "p95_ms": round(_percentile(s_lat, 95), 3),
                                "mean_ms": round(statistics.mean(latencies), 3),
                                "first_5_ms": [round(x, 3) for x in latencies[:5]],
                                "post_5_ms": [round(x, 3) for x in latencies[5:10]],
                                "recall_at_5": round(statistics.mean(r5_list), 4) if r5_list else 0.0,
                                "recall_at_10": round(statistics.mean(r10_list), 4) if r10_list else 0.0,
                                "final_plan_counts": (
                                    {"generic_plans": int(ps_final[0][1]), "custom_plans": int(ps_final[0][2])}
                                    if ps_final
                                    else {}
                                ),
                                "explain_iter_1": custom_plan_sample,
                                "explain_iter_8": post_warmup_plan_sample,
                            }
                    finally:
                        await iso_engine.dispose()
            return report
        finally:
            await db.rollback()
            for tid in tenant_ids:
                await db.execute(delete(User).where(User.id == tid))
            await db.commit()


async def main_async(args: argparse.Namespace) -> List[Dict[str, Any]]:
    engine = create_async_engine(args.database_url, echo=False)
    session_maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        reports = []
        for size in args.sizes:
            if args.investigate_prepared_plans:
                reports.append(
                    await _investigate_prepared_plans_at_scale(
                        session_maker=session_maker,
                        total_chunks=size,
                        num_queries=args.queries,
                        dim=args.dim,
                    )
                )
            else:
                reports.append(
                    await benchmark_scale(
                        session_maker=session_maker,
                        total_chunks=size,
                        num_queries=args.queries,
                        dim=args.dim,
                    )
                )
        return reports
    finally:
        await engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Document_Rag PostgreSQL/pgvector retrieval.")
    parser.add_argument("--database-url", default=settings.DATABASE_URL)
    parser.add_argument("--sizes", nargs="+", type=int, default=[10000, 50000, 100000])
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--dim", type=int, default=DEFAULT_VECTOR_DIM)
    parser.add_argument("--investigate-prepared-plans", action="store_true")
    args = parser.parse_args()

    try:
        reports = asyncio.run(main_async(args))
    except Exception as exc:
        print(
            f"Benchmark pending: PostgreSQL + pgvector unavailable ({type(exc).__name__}: {exc}).",
            file=sys.stderr,
        )
        return 2

    print(json.dumps(reports, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
