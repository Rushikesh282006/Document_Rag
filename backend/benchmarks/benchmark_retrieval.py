"""Reproducible PostgreSQL + pgvector retrieval benchmark across 10k, 50k, and 100k chunks.

Usage (from backend/):
    python -m benchmarks.benchmark_retrieval --sizes 10000 50000 100000 --queries 25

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

import numpy as np
from sqlalchemy import delete, func, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings
from app.core.security import get_password_hash
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.models.user import User
from app.services.retrieval_service import HybridRetrievalService

BENCH_EMAIL_PREFIX = "bench-tenant-"
DEFAULT_VECTOR_DIM = settings.EMBEDDING_DIMENSION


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


def _extract_plan_nodes(plan: Dict[str, Any]) -> List[str]:
    nodes = [plan.get("Node Type", "Unknown")]
    if plan.get("Index Name"):
        nodes[-1] += f"({plan['Index Name']})"
    for child in plan.get("Plans", []) or []:
        nodes.extend(_extract_plan_nodes(child))
    return nodes


async def _ensure_benchmark_tenants(
    db: AsyncSession, num_tenants: int = 5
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


async def _seed_chunks(
    db: AsyncSession,
    tenant_ids: List[uuid.UUID],
    total_chunks: int,
    dim: int,
    rng: np.random.Generator,
) -> Tuple[uuid.UUID, uuid.UUID]:
    """Seed synthetic multi-tenant documents & normalized embeddings using asyncpg COPY/bulk."""
    docs_per_tenant = 10
    doc_ids_by_tenant: Dict[uuid.UUID, List[uuid.UUID]] = {tid: [] for tid in tenant_ids}

    for tid in tenant_ids:
        for d_idx in range(docs_per_tenant):
            doc = Document(
                id=uuid.uuid4(),
                user_id=tid,
                filename=f"bench_doc_{d_idx}.pdf",
                file_path=f"/bench/{tid}/bench_doc_{d_idx}.pdf",
                status=DocumentStatus.COMPLETED,
            )
            db.add(doc)
            doc_ids_by_tenant[tid].append(doc.id)
    await db.commit()

    vocab = [
        "revenue",
        "pgvector",
        "hnsw",
        "tenant",
        "isolation",
        "latency",
        "throughput",
        "embedding",
        "retrieval",
        "fusion",
        "margin",
        "compliance",
        "encryption",
        "celery",
        "redis",
        "kubernetes",
    ]

    batch_size = 2000
    for start in range(0, total_chunks, batch_size):
        count = min(batch_size, total_chunks - start)
        raw_vecs = rng.normal(size=(count, dim)).astype(np.float32)
        norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit_vecs = raw_vecs / norms

        records = []
        for idx in range(count):
            global_idx = start + idx
            tid = tenant_ids[global_idx % len(tenant_ids)]
            doc_list = doc_ids_by_tenant[tid]
            doc_id = doc_list[(global_idx // len(tenant_ids)) % len(doc_list)]
            terms = " ".join(vocab[(global_idx + offset) % len(vocab)] for offset in range(5))
            content = (
                f"Benchmark chunk {global_idx} covering {terms} and SKU-BENCH-{global_idx % 500} "
                f"for multi-tenant retrieval benchmarking."
            )
            records.append(
                DocumentChunk(
                    id=uuid.uuid4(),
                    document_id=doc_id,
                    user_id=tid,
                    content=content,
                    page_number=(global_idx % 40) + 1,
                    embedding=unit_vecs[idx].tolist(),
                    chunk_metadata={"chunk_index": global_idx},
                )
            )
        db.add_all(records)
        await db.commit()

    await db.execute(text("ANALYZE documents;"))
    await db.execute(text("ANALYZE document_chunks;"))
    await db.commit()

    target_tenant = tenant_ids[0]
    selective_doc = doc_ids_by_tenant[target_tenant][0]
    return target_tenant, selective_doc


async def _run_explain_query(
    db: AsyncSession,
    sql_text: str,
    params: Dict[str, Any],
    session_gucs: List[str],
) -> Tuple[float, Dict[str, Any], List[str]]:
    async with db.begin_nested():
        for guc in session_gucs:
            await db.execute(text(guc))
        t0 = time.perf_counter()
        raw = (
            await db.execute(
                text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql_text}"), params
            )
        ).scalar_one()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    plan_root = raw[0]["Plan"]
    exec_ms = float(raw[0].get("Execution Time", elapsed_ms))
    buffers = {
        "shared_hit": int(plan_root.get("Shared Hit Blocks", 0)),
        "shared_read": int(plan_root.get("Shared Read Blocks", 0)),
    }
    return exec_ms, buffers, _extract_plan_nodes(plan_root)


class _StubEmbeddingService:
    """Returns pre-generated query vectors so DB benchmarks measure PostgreSQL rather than CPU inference."""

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
    raw_q = rng.normal(size=(num_queries, dim)).astype(np.float32)
    raw_q /= np.maximum(np.linalg.norm(raw_q, axis=1, keepdims=True), 1e-12)
    query_vectors = [v.tolist() for v in raw_q]
    query_terms = [
        "pgvector hnsw",
        "tenant isolation",
        "revenue margin",
        "SKU-BENCH-42",
        "celery redis",
    ]

    async with session_maker() as db:
        ext_ver = (
            await db.execute(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
        ).scalar_one_or_none()
        tenant_ids = await _ensure_benchmark_tenants(db, num_tenants=5)
        target_tenant, selective_doc = await _seed_chunks(
            db, tenant_ids=tenant_ids, total_chunks=total_chunks, dim=dim, rng=rng
        )

        vector_sql_unscoped = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   dc.embedding <=> CAST(:qvec AS vector) AS cosine_distance
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND dc.embedding IS NOT NULL
            ORDER BY dc.embedding <=> CAST(:qvec AS vector)
            LIMIT 20
        """
        vector_sql_scoped = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   dc.embedding <=> CAST(:qvec AS vector) AS cosine_distance
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND dc.document_id = :doc_id AND dc.embedding IS NOT NULL
            ORDER BY dc.embedding <=> CAST(:qvec AS vector)
            LIMIT 20
        """
        keyword_sql_indexed = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   ts_rank_cd(dc.search_vector, websearch_to_tsquery('english'::regconfig, :q), 32) AS fts_score
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND dc.search_vector @@ websearch_to_tsquery('english'::regconfig, :q)
            ORDER BY fts_score DESC
            LIMIT 20
        """
        keyword_sql_unindexed = """
            SELECT dc.id, dc.document_id, dc.user_id, dc.content, dc.page_number, d.filename,
                   ts_rank_cd(to_tsvector('english'::regconfig, dc.content), plainto_tsquery('english'::regconfig, :q)) AS fts_score
            FROM document_chunks dc
            JOIN documents d ON dc.document_id = d.id
            WHERE dc.user_id = :uid AND d.user_id = :uid AND d.status = 'COMPLETED'
              AND to_tsvector('english'::regconfig, dc.content) @@ plainto_tsquery('english'::regconfig, :q)
            ORDER BY fts_score DESC
            LIMIT 20
        """

        results: Dict[str, Any] = {
            "total_chunks": total_chunks,
            "pgvector_extension": ext_ver,
            "queries": num_queries,
            "benchmarks": {},
        }

        has_iterative = tuple(int(x) for x in str(ext_ver).split(".")[:2]) >= (0, 8) if ext_ver else False
        hnsw_gucs = ["SET LOCAL hnsw.ef_search = 100"]
        if has_iterative:
            hnsw_gucs.append("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")

        async def _measure_sql(name: str, sql_str: str, gucs: List[str], scoped: bool, is_vector: bool):
            latencies: List[float] = []
            last_plan: List[str] = []
            total_hit = 0
            total_read = 0
            for i in range(num_queries):
                params: Dict[str, Any] = {"uid": str(target_tenant)}
                if scoped:
                    params["doc_id"] = str(selective_doc)
                if is_vector:
                    params["qvec"] = "[" + ",".join(f"{x:.6f}" for x in query_vectors[i]) + "]"
                else:
                    params["q"] = query_terms[i % len(query_terms)]
                ms, bufs, plan_nodes = await _run_explain_query(db, sql_str, params, gucs)
                latencies.append(ms)
                total_hit += bufs["shared_hit"]
                total_read += bufs["shared_read"]
                last_plan = plan_nodes
            lat_sorted = sorted(latencies)
            results["benchmarks"][name] = {
                "p50_ms": round(_percentile(lat_sorted, 50), 3),
                "p95_ms": round(_percentile(lat_sorted, 95), 3),
                "mean_ms": round(statistics.mean(latencies), 3),
                "avg_shared_hit_blocks": round(total_hit / num_queries, 1),
                "avg_shared_read_blocks": round(total_read / num_queries, 1),
                "sample_plan_nodes": last_plan,
            }

        # 1. Exact vector vs HNSW (tenant-only & selective doc-scoped)
        await _measure_sql("vector_exact_tenant", vector_sql_unscoped, ["SET LOCAL enable_indexscan = off"], False, True)
        await _measure_sql("vector_hnsw_tenant", vector_sql_unscoped, hnsw_gucs, False, True)
        await _measure_sql("vector_exact_doc_scoped", vector_sql_scoped, ["SET LOCAL enable_indexscan = off"], True, True)
        await _measure_sql("vector_hnsw_doc_scoped", vector_sql_scoped, hnsw_gucs, True, True)

        # 2. Recall@5 parity: HNSW vs Exact top-5 (tenant-only and selective doc-scoped)
        for scope_label, sql_str, scoped in (
            ("recall5_tenant", vector_sql_unscoped, False),
            ("recall5_doc_scoped", vector_sql_scoped, True),
        ):
            recalls: List[float] = []
            for i in range(num_queries):
                params = {"uid": str(target_tenant), "qvec": "[" + ",".join(f"{x:.6f}" for x in query_vectors[i]) + "]"}
                if scoped:
                    params["doc_id"] = str(selective_doc)
                async with db.begin_nested():
                    await db.execute(text("SET LOCAL enable_indexscan = off"))
                    exact_ids = [r[0] for r in (await db.execute(text(sql_str), params)).all()[:5]]
                async with db.begin_nested():
                    for g in hnsw_gucs:
                        await db.execute(text(g))
                    ann_ids = [r[0] for r in (await db.execute(text(sql_str), params)).all()[:5]]
                if exact_ids:
                    recalls.append(len(set(exact_ids) & set(ann_ids)) / len(exact_ids))
            results["benchmarks"][scope_label] = round(statistics.mean(recalls), 4) if recalls else 0.0

        # 3. Keyword search: pre-GIN runtime to_tsvector vs GIN-indexed search_vector
        await _measure_sql(
            "keyword_unindexed_runtime_tsvector",
            keyword_sql_unindexed,
            ["SET LOCAL enable_indexscan = off", "SET LOCAL enable_bitmapscan = off"],
            False,
            False,
        )
        await _measure_sql("keyword_gin_search_vector", keyword_sql_indexed, [], False, False)

        # 4. End-to-end HybridRetrievalService (DB + RRF)
        hybrid_svc = HybridRetrievalService(embedding_service=_StubEmbeddingService(query_vectors))
        for label, scoped_docs in (
            ("hybrid_rrf_tenant", None),
            ("hybrid_rrf_doc_scoped", [selective_doc]),
        ):
            latencies = []
            for i in range(num_queries):
                t0 = time.perf_counter()
                await hybrid_svc.search(
                    db=db,
                    user_id=target_tenant,
                    query=query_terms[i % len(query_terms)],
                    document_ids=scoped_docs,
                    top_k=5,
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)
            lat_sorted = sorted(latencies)
            results["benchmarks"][label] = {
                "p50_ms": round(_percentile(lat_sorted, 50), 3),
                "p95_ms": round(_percentile(lat_sorted, 95), 3),
                "mean_ms": round(statistics.mean(latencies), 3),
            }

        # Cleanup benchmark tenant rows
        for tid in tenant_ids:
            await db.execute(delete(User).where(User.id == tid))
        await db.commit()
        return results


async def main_async(args: argparse.Namespace) -> List[Dict[str, Any]]:
    engine = create_async_engine(args.database_url, echo=False)
    session_maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        reports = []
        for size in args.sizes:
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
