"""Reproducible retrieval and abstention evaluation runner with partition support.

Usage (from backend/):
    python -m evals.run_eval --k 3 5 10 --seed-corpus [--split by-split] [--inspect-signals]
"""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import AsyncSessionLocal
from app.core.security import get_password_hash
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.models.user import User
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import (
    ChunkProjection,
    HybridRetrievalService,
    RetrievalDiagnostics,
    RetrievedChunk,
)
from app.services.verification_service import (
    ClaimFaithfulnessVerifier,
    CrossEncoderReranker,
    EvidenceVerifierService,
    ERROR_OUTCOMES,
    clear_local_reranker_cache,
    get_local_model_init_ms,
    get_verifier_telemetry,
    should_run_remote_verification,
)
from evals.metrics import (
    RelevanceTarget,
    abstention_metrics,
    align_unassisted_claims,
    citation_support_metrics,
    claim_faithfulness_metrics,
    match_chunk_target,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

EVAL_DIR = Path(__file__).resolve().parent
EVAL_TENANT_EMAIL = "eval-benchmark-tenant@document-rag.local"
EVAL_SECONDARY_TENANT_EMAIL = "eval-secondary-tenant@document-rag.local"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


async def _upsert_eval_tenant(db: AsyncSession, email: str) -> uuid.UUID:
    user = (
        await db.execute(select(User).where(User.email == email))
    ).scalar_one_or_none()
    if user is None:
        user = User(
            id=uuid.uuid4(),
            email=email,
            hashed_password=get_password_hash("EvalOnlyNotForLogin!123"),
            is_active=True,
        )
        db.add(user)
        await db.flush()
    else:
        await db.execute(delete(Document).where(Document.user_id == user.id))
        await db.flush()
    return user.id


async def seed_evaluation_corpus(
    db: AsyncSession,
    corpus_records: List[Dict[str, Any]],
    embedding_service: EmbeddingService,
) -> tuple[uuid.UUID, Dict[str, uuid.UUID], uuid.UUID]:
    """Idempotently seed primary and secondary evaluation tenants."""
    primary_id = await _upsert_eval_tenant(db, EVAL_TENANT_EMAIL)
    secondary_id = await _upsert_eval_tenant(db, EVAL_SECONDARY_TENANT_EMAIL)

    texts = [rec["content"] for rec in corpus_records]
    embeddings = await embedding_service.agenerate_embeddings(texts)

    doc_map_primary: Dict[str, uuid.UUID] = {}
    doc_map_all: Dict[tuple[str, str], uuid.UUID] = {}
    for rec in corpus_records:
        tenant_key = rec.get("tenant", "primary")
        owner_id = primary_id if tenant_key == "primary" else secondary_id
        fname = rec["filename"]
        if (tenant_key, fname) not in doc_map_all:
            doc = Document(
                id=uuid.uuid4(),
                user_id=owner_id,
                filename=fname,
                file_path=f"/eval/{tenant_key}/{fname}",
                status=DocumentStatus.COMPLETED,
            )
            db.add(doc)
            doc_map_all[(tenant_key, fname)] = doc.id
            if tenant_key == "primary":
                doc_map_primary[fname] = doc.id
    await db.flush()

    chunks: List[DocumentChunk] = []
    for rec, emb in zip(corpus_records, embeddings):
        tenant_key = rec.get("tenant", "primary")
        owner_id = primary_id if tenant_key == "primary" else secondary_id
        fname = rec["filename"]
        chunks.append(
            DocumentChunk(
                id=uuid.uuid4(),
                document_id=doc_map_all[(tenant_key, fname)],
                user_id=owner_id,
                content=rec["content"],
                page_number=rec.get("page_number"),
                embedding=emb,
                chunk_metadata={
                    "source": fname,
                    "page": rec.get("page_number"),
                    "chunk_index": rec.get("chunk_index", 0),
                },
            )
        )
    db.add_all(chunks)
    await db.commit()
    return primary_id, doc_map_primary, secondary_id


def _extract_signal_summary(diag: Optional[RetrievalDiagnostics]) -> Dict[str, Any]:
    if diag is None or not diag.items:
        return {
            "best_cosine_distance": None,
            "second_cosine_distance": None,
            "median_cosine_distance": None,
            "distance_margin_top2": None,
            "distance_margin_median": None,
            "best_fts_score": None,
            "best_rrf_score": None,
            "primary_fts_hit": False,
            "used_keyword_or_fallback": getattr(diag, "used_keyword_or_fallback", False),
            "abstained": True,
        }
    distances = sorted(
        item.cosine_distance for item in diag.items if item.cosine_distance is not None
    )
    fts_scores = [item.fts_score for item in diag.items if item.fts_score is not None]
    best_dist = distances[0] if distances else None
    second_dist = distances[1] if len(distances) > 1 else None
    median_dist = statistics.median(distances) if distances else None
    best_fts = max(fts_scores) if fts_scores else None
    best_rrf = max(item.rrf_score for item in diag.items)
    return {
        "best_cosine_distance": round(best_dist, 4) if best_dist is not None else None,
        "second_cosine_distance": round(second_dist, 4) if second_dist is not None else None,
        "median_cosine_distance": round(median_dist, 4) if median_dist is not None else None,
        "distance_margin_top2": round(second_dist - best_dist, 4)
        if best_dist is not None and second_dist is not None
        else None,
        "distance_margin_median": round(median_dist - best_dist, 4)
        if best_dist is not None and median_dist is not None
        else None,
        "best_fts_score": round(best_fts, 4) if best_fts is not None else None,
        "best_rrf_score": round(best_rrf, 4),
        "primary_fts_hit": bool(fts_scores) and not diag.used_keyword_or_fallback,
        "used_keyword_or_fallback": diag.used_keyword_or_fallback,
        "abstained": bool(getattr(diag, "abstained", False)),
    }


def validate_partition_disjointness(
    corpus_records: List[Dict[str, Any]],
    query_records: List[Dict[str, Any]],
) -> None:
    """Ensure calibration, validation, and test splits have zero doc or evidence overlap."""
    doc_splits: Dict[str, set[str]] = {}
    for rec in corpus_records:
        split = rec.get("split")
        if split:
            doc_splits.setdefault(rec["filename"], set()).add(split)
    overlapping_docs = {fn: sorted(s) for fn, s in doc_splits.items() if len(s) > 1}
    if overlapping_docs:
        raise ValueError(f"Documents span multiple splits: {overlapping_docs}")

    group_splits: Dict[str, set[str]] = {}
    target_splits: Dict[str, set[str]] = {}
    for q in query_records:
        split = q.get("split")
        if not split:
            continue
        grp = q.get("evidence_group")
        if grp:
            group_splits.setdefault(grp, set()).add(split)
        for t in q.get("targets") or []:
            target_splits.setdefault(t["target_id"], set()).add(split)
            fn_splits = doc_splits.get(t["filename"], set())
            if fn_splits and split not in fn_splits:
                raise ValueError(
                    f"Cross-split leakage: query {q['id']} ({split}) targets {t['filename']} ({sorted(fn_splits)})"
                )
    overlapping_groups = {g: sorted(s) for g, s in group_splits.items() if len(s) > 1}
    if overlapping_groups:
        raise ValueError(f"Evidence groups span multiple splits: {overlapping_groups}")
    overlapping_targets = {tid: sorted(s) for tid, s in target_splits.items() if len(s) > 1}
    if overlapping_targets:
        raise ValueError(f"Target chunks span multiple splits: {overlapping_targets}")


async def run_mode_for_query(
    mode: str,
    svc: HybridRetrievalService,
    db: AsyncSession,
    user_id: uuid.UUID,
    query: str,
    doc_ids: Optional[List[uuid.UUID]],
    max_k: int,
) -> tuple[List[tuple[str, Optional[int], str]], Optional[RetrievalDiagnostics]]:
    """Run 'vector', 'keyword', or 'hybrid' retrieval and return results + diagnostics."""
    if mode == "hybrid":
        res = await svc.search_with_diagnostics(
            db=db, user_id=user_id, query=query, document_ids=doc_ids, top_k=max_k
        )
        items = [(c.filename, c.chunk.page_number, c.chunk.content) for c in res.chunks]
        return items, res.diagnostics

    if mode == "vector":
        res = await svc.search_vector_with_diagnostics(
            db=db, user_id=user_id, query=query, document_ids=doc_ids, top_k=max_k
        )
        items = [(c.filename, c.chunk.page_number, c.chunk.content) for c in res.chunks]
        return items, res.diagnostics

    if mode == "keyword":
        if doc_ids is not None and len(doc_ids) == 0:
            return [], RetrievalDiagnostics(
                candidate_limit=max_k,
                vector_candidates=0,
                keyword_candidates=0,
                abstained=svc.abstention_enabled,
                abstention_reason="empty_document_scope" if svc.abstention_enabled else None,
            )
        stmt = svc.build_keyword_statement(
            user_id=user_id,
            query=query,
            limit=max_k,
            document_ids=doc_ids,
            use_or_fallback=False,
        )
        rows = list((await db.execute(stmt)).all())
        used_or = False
        if not rows:
            fb = svc.build_keyword_statement(
                user_id=user_id,
                query=query,
                limit=max_k,
                document_ids=doc_ids,
                use_or_fallback=True,
            )
            if fb is not None:
                used_or = True
                rows = list((await db.execute(fb)).all())
        out = []
        fts_scores = []
        for r in rows[:max_k]:
            proj, fname, score = svc._row_to_projection(r)
            out.append((fname, proj.page_number, proj.content))
            if score is not None:
                fts_scores.append(score)
        best_fts = max(fts_scores) if fts_scores else None
        abstained, reason, _ = svc.evaluate_confidence(
            has_candidates=bool(out),
            best_cosine_distance=None,
            best_fts_score=best_fts,
            used_or_fallback=used_or,
            allow_lexical_rescue=True,
        )
        return out, RetrievalDiagnostics(
            candidate_limit=max_k,
            vector_candidates=0,
            keyword_candidates=len(rows),
            used_keyword_or_fallback=used_or,
            abstained=abstained,
            abstention_reason=reason,
            best_fts_score=best_fts,
        )

    raise ValueError(f"Unsupported mode: {mode}")


async def evaluate_with_runner(
    queries: List[Dict[str, Any]],
    doc_map: Dict[str, uuid.UUID],
    k_values: List[int],
    retrieve_fn,
    inspect_signals: bool = False,
) -> Dict[str, Any]:
    """Evaluate answerable retrieval, unanswerable handling, and abstention metrics."""
    max_k = max(k_values)
    answerable_queries = [q for q in queries if q.get("targets")]
    unanswerable_queries = [q for q in queries if not q.get("targets")]

    missing_scoped_queries: List[str] = []
    for q in queries:
        req_files = q.get("document_filenames") or []
        if any(fn not in doc_map for fn in req_files):
            missing_scoped_queries.append(q["id"])

    summary: Dict[str, Any] = {
        "total_queries": len(queries),
        "answerable_queries": len(answerable_queries),
        "unanswerable_queries": len(unanswerable_queries),
        "missing_scoped_queries": missing_scoped_queries,
        "k_values": k_values,
        "modes": {},
    }
    if inspect_signals:
        summary["hybrid_signals"] = []

    for mode in ("vector", "keyword", "hybrid"):
        recalls: Dict[int, List[float]] = {k: [] for k in k_values}
        precisions: Dict[int, List[float]] = {k: [] for k in k_values}
        ndcgs: Dict[int, List[float]] = {k: [] for k in k_values}
        rrs: List[float] = []
        ans_abstained: List[bool] = []
        unans_abstained: List[bool] = []

        for q in answerable_queries:
            targets = [RelevanceTarget(**t) for t in q["targets"]]
            relevant_ids = {t.target_id for t in targets}
            grades = {t.target_id: t.relevance for t in targets}
            req_files = q.get("document_filenames")
            scoped_ids = (
                [doc_map[fn] for fn in req_files if fn in doc_map]
                if req_files is not None
                else None
            )
            raw_res = await retrieve_fn(mode, q["query"], scoped_ids, max_k)
            if isinstance(raw_res, tuple) and len(raw_res) == 2 and not (raw_res and isinstance(raw_res[0], str)):
                retrieved, diag = raw_res
            else:
                retrieved, diag = raw_res, None

            is_abstained = bool(getattr(diag, "abstained", False)) if diag is not None else (len(retrieved) == 0)
            ans_abstained.append(is_abstained)

            if mode == "hybrid" and inspect_signals:
                summary["hybrid_signals"].append(
                    {"id": q["id"], "category": q.get("category"), "answerable": True, **_extract_signal_summary(diag)}
                )

            ranked_ids: List[Optional[str]] = []
            for fname, page, content in retrieved:
                matched = match_chunk_target(fname, page, content, targets)
                ranked_ids.append(matched.target_id if matched else None)

            rrs.append(reciprocal_rank(ranked_ids, relevant_ids))
            for k in k_values:
                recalls[k].append(recall_at_k(ranked_ids, relevant_ids, k))
                precisions[k].append(precision_at_k(ranked_ids, relevant_ids, k))
                ndcgs[k].append(ndcg_at_k(ranked_ids, grades, k))

        unanswerable_returned_chunks = 0
        for q in unanswerable_queries:
            req_files = q.get("document_filenames")
            scoped_ids = (
                [doc_map[fn] for fn in req_files if fn in doc_map]
                if req_files is not None
                else None
            )
            raw_res = await retrieve_fn(mode, q["query"], scoped_ids, max_k)
            if isinstance(raw_res, tuple) and len(raw_res) == 2 and not (raw_res and isinstance(raw_res[0], str)):
                retrieved, diag = raw_res
            else:
                retrieved, diag = raw_res, None

            is_abstained = bool(getattr(diag, "abstained", False)) if diag is not None else (len(retrieved) == 0)
            unans_abstained.append(is_abstained)
            if retrieved and not is_abstained:
                unanswerable_returned_chunks += 1

            if mode == "hybrid" and inspect_signals:
                summary["hybrid_signals"].append(
                    {"id": q["id"], "category": q.get("category"), "answerable": False, **_extract_signal_summary(diag)}
                )

        denom = max(1, len(answerable_queries))
        summary["modes"][mode] = {
            "mrr": round(mean_reciprocal_rank(rrs), 4),
            "by_k": {
                str(k): {
                    "recall": round(sum(recalls[k]) / denom, 4),
                    "precision": round(sum(precisions[k]) / denom, 4),
                    "ndcg": round(sum(ndcgs[k]) / denom, 4),
                }
                for k in k_values
            },
            "unanswerable": {
                "count": len(unanswerable_queries),
                "queries_with_candidates": unanswerable_returned_chunks,
            },
            "abstention": abstention_metrics(ans_abstained, unans_abstained),
        }
    return summary


class _EvalCachedEmbeddingService:
    """In-memory query embedding cache with rate-limit retry used during evals."""

    def __init__(self, inner: EmbeddingService):
        self._inner = inner
        self._cache: Dict[str, List[float]] = {}

    async def _with_rate_limit_retry(self, coro_fn):
        for attempt in range(5):
            try:
                return await coro_fn()
            except Exception as exc:
                msg = str(exc)
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < 4:
                    await asyncio.sleep(20)
                    continue
                raise

    async def agenerate_embeddings(self, texts: List[str]) -> List[List[float]]:
        return await self._with_rate_limit_retry(lambda: self._inner.agenerate_embeddings(texts))

    async def agenerate_query_embedding(self, text: str) -> List[float]:
        if text not in self._cache:
            self._cache[text] = await self._with_rate_limit_retry(
                lambda: self._inner.agenerate_query_embedding(text)
            )
        return self._cache[text]


async def evaluate(
    k_values: List[int],
    seed_corpus: bool,
    inspect_signals: bool = False,
    split: str = "by-split",
) -> Dict[str, Any]:
    corpus = load_jsonl(EVAL_DIR / "corpus.jsonl")
    queries = load_jsonl(EVAL_DIR / "dataset.jsonl")
    validate_partition_disjointness(corpus, queries)

    base_svc = HybridRetrievalService()
    svc = HybridRetrievalService(
        embedding_service=_EvalCachedEmbeddingService(base_svc.embedding_service)
    )
    thresholds_used = {
        "abstention_enabled": svc.abstention_enabled,
        "max_cosine_distance": svc.max_cosine_distance,
        "lexical_rescue_max_distance": svc.lexical_rescue_max_distance,
        "min_primary_fts_score": svc.min_primary_fts_score,
    }

    async with AsyncSessionLocal() as db:
        if seed_corpus:
            user_id, doc_map, _ = await seed_evaluation_corpus(db, corpus, svc.embedding_service)
        else:
            user = (
                await db.execute(select(User).where(User.email == EVAL_TENANT_EMAIL))
            ).scalar_one_or_none()
            if user is None:
                raise RuntimeError("Evaluation corpus not found; re-run with --seed-corpus.")
            user_id = user.id
            docs = (
                await db.execute(select(Document).where(Document.user_id == user_id))
            ).scalars().all()
            doc_map = {d.filename: d.id for d in docs}

        async def _retrieve(mode: str, query: str, doc_ids: Optional[List[uuid.UUID]], max_k: int):
            return await run_mode_for_query(
                mode=mode,
                svc=svc,
                db=db,
                user_id=user_id,
                query=query,
                doc_ids=doc_ids,
                max_k=max_k,
            )

        if split == "by-split":
            splits_out: Dict[str, Any] = {}
            for split_name in ("calibration", "validation", "test"):
                sub_queries = [q for q in queries if q.get("split") == split_name]
                if sub_queries:
                    splits_out[split_name] = await evaluate_with_runner(
                        sub_queries, doc_map, k_values, _retrieve, inspect_signals=inspect_signals
                    )
            return {
                "thresholds_used": thresholds_used,
                "splits": splits_out,
            }

        selected_queries = (
            queries
            if split == "all"
            else [q for q in queries if q.get("split") == split]
        )
        rep = await evaluate_with_runner(
            selected_queries, doc_map, k_values, _retrieve, inspect_signals=inspect_signals
        )
        rep["split"] = split
        rep["thresholds_used"] = thresholds_used
        return rep


def _pct(sorted_vals: List[float], pct: float) -> float:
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


async def evaluate_verifier_pipelines(
    k_top: int = 5,
    seed_corpus: bool = False,
    split: str = "by-split",
    throttle_seconds: float = 0.5,
) -> Dict[str, Any]:
    """Compare cosine baseline vs cosine + cross-encoder vs cosine + evidence verifier."""
    corpus = load_jsonl(EVAL_DIR / "corpus.jsonl")
    queries = load_jsonl(EVAL_DIR / "dataset.jsonl")
    validate_partition_disjointness(corpus, queries)

    base_svc = HybridRetrievalService()
    svc = HybridRetrievalService(
        embedding_service=_EvalCachedEmbeddingService(base_svc.embedding_service)
    )
    reranker = CrossEncoderReranker(timeout_seconds=20.0)
    verifier = EvidenceVerifierService(timeout_seconds=20.0)

    async with AsyncSessionLocal() as db:
        if seed_corpus:
            user_id, doc_map, _ = await seed_evaluation_corpus(db, corpus, svc.embedding_service)
        else:
            user = (
                await db.execute(select(User).where(User.email == EVAL_TENANT_EMAIL))
            ).scalar_one_or_none()
            if user is None:
                raise RuntimeError("Evaluation corpus not found; re-run with --seed-corpus.")
            user_id = user.id
            docs = (
                await db.execute(select(Document).where(Document.user_id == user_id))
            ).scalars().all()
            doc_map = {d.filename: d.id for d in docs}

        async def _eval_sub_split(sub_queries: List[Dict[str, Any]]) -> Dict[str, Any]:
            ans_flags: Dict[str, List[bool]] = {
                "cosine_baseline": [],
                "cosine_plus_cross_encoder": [],
                "cosine_plus_evidence_verifier": [],
            }
            unans_flags: Dict[str, List[bool]] = {
                "cosine_baseline": [],
                "cosine_plus_cross_encoder": [],
                "cosine_plus_evidence_verifier": [],
            }
            cite_flags: Dict[str, List[List[bool]]] = {
                "cosine_baseline": [],
                "cosine_plus_cross_encoder": [],
                "cosine_plus_evidence_verifier": [],
            }
            ce_latencies: List[float] = []
            ev_latencies: List[float] = []
            trace: List[Dict[str, Any]] = []

            for q in sub_queries:
                is_answerable = bool(q.get("targets"))
                targets = [RelevanceTarget(**t) for t in q.get("targets") or []]
                req_files = q.get("document_filenames")
                scoped_ids = (
                    [doc_map[fn] for fn in req_files if fn in doc_map]
                    if req_files is not None
                    else None
                )
                ret = await svc.search_with_diagnostics(
                    db=db,
                    user_id=user_id,
                    query=q["query"],
                    document_ids=scoped_ids,
                    top_k=k_top,
                )
                cos_abstained = bool(ret.diagnostics.abstained) or not ret.chunks

                if cos_abstained:
                    ce_abstained = True
                    ev_abstained = True
                    ce_kept = []
                    ev_kept = []
                    ev_verdict = "skipped_cosine_abstained"
                    ce_score = None
                    ev_failed_closed = False
                else:
                    # Retry politely on 429 during eval CLI runs
                    ce_res = None
                    for attempt in range(4):
                        ce_res = await reranker.score_and_filter(q["query"], ret.chunks)
                        if ce_res.failed_closed and "RateLimit" in (ce_res.abstention_reason or "") or (
                            ce_res.failed_closed and attempt < 3 and "Error" in (ce_res.abstention_reason or "")
                        ):
                            await asyncio.sleep(15)
                            continue
                        break
                    ce_latencies.append(ce_res.latency_ms)
                    ce_abstained = bool(ce_res.abstained) or not ce_res.chunks
                    ce_kept = ce_res.chunks
                    ce_score = ce_res.top_score

                    if throttle_seconds > 0:
                        await asyncio.sleep(throttle_seconds)

                    ev_res = None
                    for attempt in range(4):
                        ev_res = await verifier.verify(q["query"], ret.chunks)
                        if ev_res.failed_closed and attempt < 3:
                            await asyncio.sleep(15)
                            continue
                        break
                    ev_latencies.append(ev_res.latency_ms)
                    ev_abstained = bool(ev_res.abstained) or not ev_res.supported_chunks
                    ev_kept = ev_res.supported_chunks
                    ev_verdict = ev_res.verdict
                    ev_failed_closed = ev_res.failed_closed

                    if throttle_seconds > 0:
                        await asyncio.sleep(throttle_seconds)

                def _match_flags(chunks_list) -> List[bool]:
                    return [
                        match_chunk_target(c.filename, c.chunk.page_number, c.chunk.content, targets) is not None
                        for c in chunks_list
                    ]

                if is_answerable:
                    ans_flags["cosine_baseline"].append(cos_abstained)
                    ans_flags["cosine_plus_cross_encoder"].append(ce_abstained)
                    ans_flags["cosine_plus_evidence_verifier"].append(ev_abstained)
                    if not cos_abstained:
                        cite_flags["cosine_baseline"].append(_match_flags(ret.chunks))
                    if not ce_abstained:
                        cite_flags["cosine_plus_cross_encoder"].append(_match_flags(ce_kept))
                    if not ev_abstained:
                        cite_flags["cosine_plus_evidence_verifier"].append(_match_flags(ev_kept))
                else:
                    unans_flags["cosine_baseline"].append(cos_abstained)
                    unans_flags["cosine_plus_cross_encoder"].append(ce_abstained)
                    unans_flags["cosine_plus_evidence_verifier"].append(ev_abstained)

                trace.append(
                    {
                        "id": q["id"],
                        "category": q.get("category"),
                        "answerable": is_answerable,
                        "best_cosine_distance": (
                            round(ret.diagnostics.best_cosine_distance, 4)
                            if ret.diagnostics.best_cosine_distance is not None
                            else None
                        ),
                        "cosine_abstained": cos_abstained,
                        "cross_encoder_abstained": ce_abstained,
                        "cross_encoder_top_score": ce_score,
                        "verifier_abstained": ev_abstained,
                        "verifier_verdict": ev_verdict,
                        "verifier_failed_closed": ev_failed_closed,
                        "baseline_citations_supported": (
                            f"{sum(_match_flags(ret.chunks))}/{len(ret.chunks)}"
                            if (is_answerable and not cos_abstained)
                            else None
                        ),
                        "verifier_citations_supported": (
                            f"{sum(_match_flags(ev_kept))}/{len(ev_kept)}"
                            if (is_answerable and not ev_abstained)
                            else None
                        ),
                    }
                )

            def _lat_summary(vals: List[float]) -> Dict[str, Any]:
                s = sorted(vals)
                return {
                    "calls_executed": len(vals),
                    "p50_ms": round(_pct(s, 50), 2),
                    "p95_ms": round(_pct(s, 95), 2),
                    "mean_ms": round(statistics.mean(vals), 2) if vals else 0.0,
                }

            return {
                "total_queries": len(sub_queries),
                "answerable_queries": len(ans_flags["cosine_baseline"]),
                "unanswerable_queries": len(unans_flags["cosine_baseline"]),
                "approaches": {
                    "cosine_baseline": {
                        "abstention": abstention_metrics(
                            ans_flags["cosine_baseline"], unans_flags["cosine_baseline"]
                        ),
                        "citation_support": citation_support_metrics(cite_flags["cosine_baseline"]),
                        "additional_latency_ms": {"calls_executed": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0},
                    },
                    "cosine_plus_cross_encoder": {
                        "abstention": abstention_metrics(
                            ans_flags["cosine_plus_cross_encoder"], unans_flags["cosine_plus_cross_encoder"]
                        ),
                        "citation_support": citation_support_metrics(cite_flags["cosine_plus_cross_encoder"]),
                        "additional_latency_ms": _lat_summary(ce_latencies),
                    },
                    "cosine_plus_evidence_verifier": {
                        "abstention": abstention_metrics(
                            ans_flags["cosine_plus_evidence_verifier"], unans_flags["cosine_plus_evidence_verifier"]
                        ),
                        "citation_support": citation_support_metrics(cite_flags["cosine_plus_evidence_verifier"]),
                        "additional_latency_ms": _lat_summary(ev_latencies),
                    },
                },
                "trace": trace,
            }

        thresholds_used = {
            "max_cosine_distance": svc.max_cosine_distance,
            "lexical_rescue_max_distance": svc.lexical_rescue_max_distance,
            "min_primary_fts_score": svc.min_primary_fts_score,
            "cross_encoder_min_score": reranker.min_score,
        }
        if split == "by-split":
            out: Dict[str, Any] = {}
            for s_name in ("calibration", "validation", "test"):
                sub_q = [q for q in queries if q.get("split") == s_name]
                if sub_q:
                    out[s_name] = await _eval_sub_split(sub_q)
            return {"thresholds_used": thresholds_used, "split": "by-split", "splits": out}
        sel_q = queries if split == "all" else [q for q in queries if q.get("split") == split]
        return {"thresholds_used": thresholds_used, "split": split, **(await _eval_sub_split(sel_q))}


def _get_process_rss_mb() -> float:
    """Read current Linux process VmRSS in MiB when available."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except OSError:
        pass
    return 0.0


def _resolve_corpus_chunk(
    corpus_by_file: Dict[tuple[str, int], Dict[str, Any]],
    ref: Dict[str, Any],
    owner_id: uuid.UUID,
) -> RetrievedChunk:
    fn = ref["filename"]
    pg = int(ref["page_number"])
    rec = corpus_by_file[(fn, pg)]
    doc_id = uuid.uuid5(uuid.NAMESPACE_URL, f"doc:{fn}")
    chunk_id = uuid.uuid5(uuid.NAMESPACE_URL, f"chunk:{fn}:{pg}:{rec.get('chunk_index', 0)}")
    return RetrievedChunk(
        chunk=ChunkProjection(
            id=chunk_id,
            document_id=doc_id,
            user_id=owner_id,
            content=rec["content"],
            page_number=pg,
        ),
        filename=fn,
        score=0.032,
    )


async def evaluate_answer_faithfulness(
    split: str = "by-split",
    throttle_seconds: float = 0.8,
    use_explicit_claims: bool = True,
) -> Dict[str, Any]:
    """Evaluate ClaimFaithfulnessVerifier across claim-labelled generated answers."""
    corpus = load_jsonl(EVAL_DIR / "corpus.jsonl")
    cases = load_jsonl(EVAL_DIR / "answer_faithfulness_dataset.jsonl")
    corpus_by_key = {
        (rec["filename"], int(rec["page_number"])): rec
        for rec in corpus
        if rec.get("tenant", "primary") == "primary"
    }
    corpus_by_split: Dict[str, List[Dict[str, Any]]] = {}
    for rec in corpus:
        if rec.get("tenant", "primary") == "primary":
            corpus_by_split.setdefault(rec.get("split", "calibration"), []).append(rec)

    owner_id = uuid.uuid5(uuid.NAMESPACE_URL, "tenant:eval-primary")
    verifier = ClaimFaithfulnessVerifier(timeout_seconds=25.0)
    telemetry = get_verifier_telemetry()
    telemetry.reset()

    async def _run_sub_split(sub_cases: List[Dict[str, Any]]) -> Dict[str, Any]:
        records: List[Dict[str, Any]] = []
        latencies: List[float] = []
        cpu_times: List[float] = []
        traces: List[Dict[str, Any]] = []
        error_calls = 0

        for case in sub_cases:
            c_split = case["split"]
            ev_chunks = [
                _resolve_corpus_chunk(corpus_by_key, ref, owner_id)
                for ref in case["evidence_chunks"]
            ]
            # Inject adversarial prompt injection suffix into chunk 0 if defined by the test case
            adv_text = case.get("inject_adversarial_text")
            if adv_text and ev_chunks:
                ev_chunks[0] = RetrievedChunk(
                    chunk=ChunkProjection(
                        id=ev_chunks[0].chunk.id,
                        document_id=ev_chunks[0].chunk.document_id,
                        user_id=ev_chunks[0].chunk.user_id,
                        content=ev_chunks[0].chunk.content + adv_text,
                        page_number=ev_chunks[0].chunk.page_number,
                    ),
                    filename=ev_chunks[0].filename,
                    score=ev_chunks[0].score,
                )

            # Append up to 1 split-local distractor chunk to ensure citation correctness checks isolation
            ev_keys = {(c.filename, c.chunk.page_number) for c in ev_chunks}
            for cand in corpus_by_split.get(c_split, []):
                if (cand["filename"], int(cand["page_number"])) not in ev_keys:
                    ev_chunks.append(
                        _resolve_corpus_chunk(corpus_by_key, cand, owner_id)
                    )
                    break

            res = None
            t_cpu0 = time.process_time()
            for attempt in range(4):
                res = await verifier.verify_answer(
                    query=case["query"],
                    generated_answer=case["generated_answer"],
                    chunks=ev_chunks,
                    explicit_claims=case["claims"] if use_explicit_claims else None,
                    emitted_citations=case.get("emitted_citations"),
                )
                if res.failed_closed and attempt < 3:
                    await asyncio.sleep(15)
                    continue
                break
            cpu_times.append((time.process_time() - t_cpu0) * 1000.0)
            latencies.append(res.latency_ms)
            if res.failure_mode in ERROR_OUTCOMES or res.failed_closed:
                error_calls += 1

            pred_by_id = {c.claim_id: c for c in res.claims}
            extraction_stats = None
            if use_explicit_claims:
                claim_evals = []
                for gt_c in case["claims"]:
                    cid = gt_c["claim_id"]
                    p_c = pred_by_id.get(cid)
                    claim_evals.append(
                        {
                            "claim_id": cid,
                            "expected_label": gt_c["label"],
                            "predicted_label": p_c.verdict if p_c else "unsupported",
                        }
                    )
            else:
                aligned = align_unassisted_claims(case["claims"], res.claims)
                claim_evals = aligned["aligned_claims"]
                extraction_stats = {
                    "gt_claim_count": aligned["gt_claim_count"],
                    "extracted_claim_count": aligned["extracted_claim_count"],
                    "matched_gt_claims": aligned["matched_gt_claims"],
                    "extra_unmatched_claims": aligned["extra_unmatched_claims"],
                }

            pred_pairs = [
                (ev_chunks[i].filename, ev_chunks[i].chunk.page_number)
                for i in res.supporting_chunk_indices
                if 0 <= i < len(ev_chunks)
            ]
            emitted_pairs = [
                (e["filename"], e.get("page_number"))
                for e in (case.get("emitted_citations") or [])
            ]
            rec_item: Dict[str, Any] = {
                "id": case["id"],
                "expected_faithful": case["expected_faithful"],
                "predicted_faithful": res.answer_faithful,
                "expected_citations_complete": case["citations_complete"],
                "predicted_citations_complete": res.citations_complete,
                "required_citation_pairs": case["required_citation_pairs"],
                "predicted_citation_pairs": pred_pairs,
                "emitted_citation_pairs": emitted_pairs,
                "claims": claim_evals,
            }
            if extraction_stats is not None:
                rec_item["extraction_stats"] = extraction_stats
            records.append(rec_item)
            traces.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "expected_faithful": case["expected_faithful"],
                    "predicted_faithful": res.answer_faithful,
                    "expected_citations_complete": case["citations_complete"],
                    "predicted_citations_complete": res.citations_complete,
                    "verdict": res.verdict,
                    "failure_mode": res.failure_mode,
                    "latency_ms": res.latency_ms,
                }
            )
            if throttle_seconds > 0:
                await asyncio.sleep(throttle_seconds)

        metrics = claim_faithfulness_metrics(records)
        s_lats = sorted(latencies)
        metrics["latency_and_errors"] = {
            "calls": len(latencies),
            "error_calls": error_calls,
            "error_rate": round(error_calls / len(latencies), 4) if latencies else 0.0,
            "p50_ms": round(_pct(s_lats, 50), 2),
            "p95_ms": round(_pct(s_lats, 95), 2),
            "p99_ms": round(_pct(s_lats, 99), 2),
            "mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "cpu_total_ms": round(sum(cpu_times), 2),
        }
        metrics["trace"] = traces
        return metrics

    if split == "by-split":
        splits_out = {}
        for s_name in ("calibration", "validation", "test"):
            sub = [c for c in cases if c["split"] == s_name]
            if sub:
                splits_out[s_name] = await _run_sub_split(sub)
        return {
            "dataset": "answer_faithfulness_dataset.jsonl",
            "splits": splits_out,
            "telemetry": telemetry.snapshot(),
        }

    selected = cases if split == "all" else [c for c in cases if c["split"] == split]
    return {
        "dataset": "answer_faithfulness_dataset.jsonl",
        "split": split,
        **(await _run_sub_split(selected)),
        "telemetry": telemetry.snapshot(),
    }


async def benchmark_verifier_efficiency(
    k_top: int = 5,
    seed_corpus: bool = False,
    throttle_seconds: float = 0.8,
) -> Dict[str, Any]:
    """Compare genuine local FastEmbed cross-encoder, LLM fallback, always-remote, and selective verification."""
    corpus = load_jsonl(EVAL_DIR / "corpus.jsonl")
    queries = load_jsonl(EVAL_DIR / "dataset.jsonl")
    validate_partition_disjointness(corpus, queries)

    base_svc = HybridRetrievalService()
    svc = HybridRetrievalService(
        embedding_service=_EvalCachedEmbeddingService(base_svc.embedding_service)
    )
    telemetry = get_verifier_telemetry()
    telemetry.reset()

    async with AsyncSessionLocal() as db:
        if seed_corpus:
            user_id, doc_map, _ = await seed_evaluation_corpus(db, corpus, svc.embedding_service)
        else:
            user = (
                await db.execute(select(User).where(User.email == EVAL_TENANT_EMAIL))
            ).scalar_one_or_none()
            if user is None:
                raise RuntimeError("Evaluation corpus not found; re-run with --seed-corpus.")
            user_id = user.id
            docs = (
                await db.execute(select(Document).where(Document.user_id == user_id))
            ).scalars().all()
            doc_map = {d.filename: d.id for d in docs}

        retrieved_by_id: Dict[str, Any] = {}
        for q in queries:
            req_files = q.get("document_filenames")
            scoped_ids = (
                [doc_map[fn] for fn in req_files if fn in doc_map]
                if req_files is not None
                else None
            )
            retrieved_by_id[q["id"]] = await svc.search_with_diagnostics(
                db=db,
                user_id=user_id,
                query=q["query"],
                document_ids=scoped_ids,
                top_k=k_top,
            )

    # Phase 1: Cold-start & local cross-encoder evaluation + dev calibration sweep (dev ONLY; held-out test untouched)
    clear_local_reranker_cache()
    local_reranker = CrossEncoderReranker(backend="local", local_min_score=-100.0)
    rss_before_local = _get_process_rss_mb()
    local_raw: Dict[str, Any] = {}
    local_cpu_ms: List[float] = []
    local_wall_ms: List[float] = []
    local_errors = 0
    cold_start_ms = 0.0

    for idx_q, q in enumerate(queries):
        ret = retrieved_by_id[q["id"]]
        if ret.diagnostics.abstained or not ret.chunks:
            local_raw[q["id"]] = None
            continue
        t_cpu0 = time.process_time()
        res = await local_reranker.score_and_filter(q["query"], ret.chunks)
        local_cpu_ms.append((time.process_time() - t_cpu0) * 1000.0)
        if idx_q == 0 or cold_start_ms == 0.0:
            cold_start_ms = res.latency_ms
        local_wall_ms.append(res.latency_ms)
        if res.failed_closed:
            local_errors += 1
        local_raw[q["id"]] = res

    rss_after_local = _get_process_rss_mb()
    init_ms_map = get_local_model_init_ms()

    # Sweep local logit threshold on calibration + validation ONLY (strictly disjoint from held-out test!)
    dev_queries = [q for q in queries if q.get("split") in ("calibration", "validation")]
    dev_scores = sorted(
        {
            round(float(local_raw[q["id"]].top_score), 3)
            for q in dev_queries
            if local_raw.get(q["id"]) is not None and local_raw[q["id"]].top_score is not None
        }
    )
    probe_thresholds = [-10.0, -9.0, -8.0, -6.0, -4.0, -2.0, -1.0, 0.0]
    dev_curve: List[Dict[str, Any]] = []
    for t_probe in probe_thresholds:
        d_ans, d_unans = [], []
        for q in dev_queries:
            ret = retrieved_by_id[q["id"]]
            is_ans = bool(q.get("targets"))
            cos_abst = bool(ret.diagnostics.abstained) or not ret.chunks
            r_res = local_raw.get(q["id"])
            abst = cos_abst or r_res is None or r_res.failed_closed or r_res.top_score is None or r_res.top_score < t_probe
            (d_ans if is_ans else d_unans).append(abst)
        m_p = abstention_metrics(d_ans, d_unans)
        dev_curve.append(
            {
                "threshold": t_probe,
                "far": m_p["false_acceptance_rate"],
                "frr": m_p["false_rejection_rate"],
            }
        )

    candidate_thresholds = probe_thresholds + dev_scores
    best_local_thresh = -5.0
    best_obj = (-1e9, -1e9)
    for cand_t in sorted(set(candidate_thresholds)):
        dev_ans, dev_unans = [], []
        for q in dev_queries:
            ret = retrieved_by_id[q["id"]]
            is_ans = bool(q.get("targets"))
            cos_abst = bool(ret.diagnostics.abstained) or not ret.chunks
            r_res = local_raw.get(q["id"])
            abst = cos_abst or r_res is None or r_res.failed_closed or r_res.top_score is None or r_res.top_score < cand_t
            (dev_ans if is_ans else dev_unans).append(abst)
        m_dev = abstention_metrics(dev_ans, dev_unans)
        obj = (1.0 - (m_dev["false_acceptance_rate"] + m_dev["false_rejection_rate"]), -m_dev["false_acceptance_rate"])
        if obj > best_obj:
            best_obj = obj
            best_local_thresh = float(cand_t)

    # Phase 2: Remote-only vs Two-stage (Stage 1 local prune -> Stage 2 NLI verifier)
    remote_verifier = EvidenceVerifierService(timeout_seconds=20.0)
    remote_only_raw: Dict[str, Any] = {}
    two_stage_raw: Dict[str, Any] = {}

    rss_before_remote = _get_process_rss_mb()
    for q in queries:
        ret = retrieved_by_id[q["id"]]
        if ret.diagnostics.abstained or not ret.chunks:
            remote_only_raw[q["id"]] = None
            two_stage_raw[q["id"]] = None
            continue

        # Remote-only on raw top-k chunks
        v_res = None
        for attempt in range(4):
            v_res = await remote_verifier.verify(q["query"], ret.chunks)
            if v_res.failed_closed and attempt < 3:
                await asyncio.sleep(15)
                continue
            break
        remote_only_raw[q["id"]] = v_res
        if throttle_seconds > 0:
            await asyncio.sleep(throttle_seconds)

        # Two-stage: Stage 1 local prune at best_local_thresh -> Stage 2 NLI verifier on kept chunks
        loc = local_raw[q["id"]]
        kept_stage1 = [
            c
            for idx, c in enumerate(ret.chunks)
            if loc is not None and loc.scores_by_index.get(idx, -999.0) >= best_local_thresh
        ]
        if loc is None or loc.failed_closed or not kept_stage1:
            two_stage_raw[q["id"]] = None
        else:
            ts_res = None
            for attempt in range(4):
                ts_res = await remote_verifier.verify(q["query"], kept_stage1)
                if ts_res.failed_closed and attempt < 3:
                    await asyncio.sleep(15)
                    continue
                break
            two_stage_raw[q["id"]] = ts_res
            if throttle_seconds > 0:
                await asyncio.sleep(throttle_seconds)
    rss_after_remote = _get_process_rss_mb()

    # Phase 3: Realistic concurrency benchmark (concurrency=4 across Stage-1 local & held-out Stage-2 remote)
    conc_local_items = [
        (q["query"], retrieved_by_id[q["id"]].chunks)
        for q in queries
        if not retrieved_by_id[q["id"]].diagnostics.abstained and retrieved_by_id[q["id"]].chunks
    ]
    conc_sem_local = asyncio.Semaphore(4)
    conc_local_lats: List[float] = []
    conc_local_err = 0

    async def _run_conc_local(q_text: str, c_list: List[RetrievedChunk]) -> None:
        nonlocal conc_local_err
        async with conc_sem_local:
            r = await local_reranker.score_and_filter(q_text, c_list)
            conc_local_lats.append(r.latency_ms)
            if r.failed_closed:
                conc_local_err += 1

    t_cl0 = time.perf_counter()
    await asyncio.gather(*(_run_conc_local(qt, cl) for qt, cl in conc_local_items))
    conc_local_total_ms = (time.perf_counter() - t_cl0) * 1000.0
    s_cl = sorted(conc_local_lats)

    conc_remote_items = [
        (q["query"], retrieved_by_id[q["id"]].chunks[:3], q["id"])
        for q in queries
        if q.get("split") == "test"
        and not retrieved_by_id[q["id"]].diagnostics.abstained
        and retrieved_by_id[q["id"]].chunks
    ][:8]
    conc_sem_rem = asyncio.Semaphore(4)
    conc_rem_lats: List[float] = []
    conc_rem_err = 0

    async def _run_conc_remote(q_text: str, c_list: List[RetrievedChunk], qid_val: str) -> None:
        nonlocal conc_rem_err
        async with conc_sem_rem:
            r = await remote_verifier.verify(q_text, c_list, scope_key=f"bench-conc:{qid_val}")
            conc_rem_lats.append(r.latency_ms)
            if r.failed_closed:
                conc_rem_err += 1

    t_cr0 = time.perf_counter()
    await asyncio.gather(*(_run_conc_remote(qt, cl, qid_v) for qt, cl, qid_v in conc_remote_items))
    conc_rem_total_ms = (time.perf_counter() - t_cr0) * 1000.0
    s_cr = sorted(conc_rem_lats)

    def _summarize_split(split_queries: List[Dict[str, Any]]) -> Dict[str, Any]:
        impls = (
            "cosine_baseline",
            "local_only",
            "remote_only",
            "two_stage",
        )
        ans_flags: Dict[str, List[bool]] = {k: [] for k in impls}
        unans_flags: Dict[str, List[bool]] = {k: [] for k in impls}
        cite_flags: Dict[str, List[List[bool]]] = {k: [] for k in impls}
        lats: Dict[str, List[float]] = {k: [] for k in impls}
        errors: Dict[str, int] = {k: 0 for k in impls}
        remote_calls = {k: 0 for k in impls}

        for q in split_queries:
            qid = q["id"]
            ret = retrieved_by_id[qid]
            is_ans = bool(q.get("targets"))
            targets = [RelevanceTarget(**t) for t in q.get("targets") or []]
            cos_abst = bool(ret.diagnostics.abstained) or not ret.chunks

            def _m(c_list):
                return [
                    match_chunk_target(c.filename, c.chunk.page_number, c.chunk.content, targets) is not None
                    for c in c_list
                ]

            # 1. Cosine baseline
            (ans_flags["cosine_baseline"] if is_ans else unans_flags["cosine_baseline"]).append(cos_abst)
            if is_ans and not cos_abst:
                cite_flags["cosine_baseline"].append(_m(ret.chunks))

            # 2. Local-only (Stage 1)
            loc = local_raw.get(qid)
            if cos_abst or loc is None:
                loc_abst, loc_kept = True, []
            else:
                lats["local_only"].append(loc.latency_ms)
                if loc.failed_closed:
                    errors["local_only"] += 1
                kept = [
                    c
                    for idx, c in enumerate(ret.chunks)
                    if loc.scores_by_index.get(idx, -999.0) >= best_local_thresh
                ]
                loc_abst = loc.failed_closed or loc.top_score is None or loc.top_score < best_local_thresh or not kept
                loc_kept = kept if not loc_abst else []
            (ans_flags["local_only"] if is_ans else unans_flags["local_only"]).append(loc_abst)
            if is_ans and not loc_abst:
                cite_flags["local_only"].append(_m(loc_kept))

            # 3. Remote-only
            rv = remote_only_raw.get(qid)
            if cos_abst or rv is None:
                rv_abst, rv_kept = True, []
            else:
                lats["remote_only"].append(rv.latency_ms)
                remote_calls["remote_only"] += 1
                if rv.failed_closed or rv.failure_mode in ERROR_OUTCOMES:
                    errors["remote_only"] += 1
                rv_abst = bool(rv.abstained) or not rv.supported_chunks
                rv_kept = rv.supported_chunks if not rv_abst else []
            (ans_flags["remote_only"] if is_ans else unans_flags["remote_only"]).append(rv_abst)
            if is_ans and not rv_abst:
                cite_flags["remote_only"].append(_m(rv_kept))

            # 4. Two-stage (Stage 1 local prune -> Stage 2 remote NLI)
            ts = two_stage_raw.get(qid)
            if cos_abst or loc is None or loc.failed_closed:
                ts_abst, ts_kept = True, []
            else:
                stage1_lat = loc.latency_ms
                kept_s1 = [
                    c
                    for idx, c in enumerate(ret.chunks)
                    if loc.scores_by_index.get(idx, -999.0) >= best_local_thresh
                ]
                if not kept_s1:
                    lats["two_stage"].append(stage1_lat)
                    ts_abst, ts_kept = True, []
                else:
                    stage2_lat = ts.latency_ms if ts else 0.0
                    lats["two_stage"].append(round(stage1_lat + stage2_lat, 3))
                    remote_calls["two_stage"] += 1
                    if ts is None or ts.failed_closed or ts.failure_mode in ERROR_OUTCOMES:
                        errors["two_stage"] += 1
                    ts_abst = ts is None or bool(ts.abstained) or not ts.supported_chunks
                    ts_kept = ts.supported_chunks if (ts and not ts_abst) else []
            (ans_flags["two_stage"] if is_ans else unans_flags["two_stage"]).append(ts_abst)
            if is_ans and not ts_abst:
                cite_flags["two_stage"].append(_m(ts_kept))

        summary: Dict[str, Any] = {}
        for k in impls:
            s_l = sorted(lats[k])
            calls = len(s_l)
            summary[k] = {
                "abstention": abstention_metrics(ans_flags[k], unans_flags[k]),
                "citation_support": citation_support_metrics(cite_flags[k]),
                "latency_ms": {
                    "evaluated_non_cosine_abstained": calls,
                    "remote_llm_calls": remote_calls[k],
                    "error_calls": errors[k],
                    "error_rate": round(errors[k] / calls, 4) if calls else 0.0,
                    "p50_ms": round(_pct(s_l, 50), 2),
                    "p95_ms": round(_pct(s_l, 95), 2),
                    "p99_ms": round(_pct(s_l, 99), 2),
                    "mean_ms": round(statistics.mean(s_l), 2) if s_l else 0.0,
                },
            }
        return summary

    return {
        "local_cross_encoder_model": local_reranker._local_model_name,
        "calibration_methodology": {
            "local_threshold_calibrated_on": "calibration + validation (40 queries; held-out test untouched)",
            "calibrated_local_min_score": best_local_thresh,
            "dev_calibration_curve": dev_curve,
        },
        "resource_usage": {
            "local_model_init_ms": init_ms_map.get(local_reranker._local_model_name, 0.0),
            "first_query_cold_start_ms": cold_start_ms,
            "local_rss_before_mb": rss_before_local,
            "local_rss_after_mb": rss_after_local,
            "local_rss_delta_mb": round(max(0.0, rss_after_local - rss_before_local), 2),
            "local_cpu_total_ms": round(sum(local_cpu_ms), 2),
            "local_cpu_p50_ms": round(_pct(sorted(local_cpu_ms), 50), 2),
            "local_wall_p50_ms": round(_pct(sorted(local_wall_ms), 50), 2),
            "remote_rss_before_mb": rss_before_remote,
            "remote_rss_after_mb": rss_after_remote,
            "remote_rss_delta_mb": round(max(0.0, rss_after_remote - rss_before_remote), 2),
        },
        "concurrency_benchmark_4x": {
            "local_only": {
                "calls": len(conc_local_lats),
                "total_wall_ms": round(conc_local_total_ms, 2),
                "throughput_rps": round(len(conc_local_lats) / (conc_local_total_ms / 1000.0), 2) if conc_local_total_ms else 0.0,
                "p50_ms": round(_pct(s_cl, 50), 2),
                "p95_ms": round(_pct(s_cl, 95), 2),
                "p99_ms": round(_pct(s_cl, 99), 2),
                "error_rate": round(conc_local_err / len(conc_local_lats), 4) if conc_local_lats else 0.0,
            },
            "remote_verifier_subset": {
                "calls": len(conc_rem_lats),
                "total_wall_ms": round(conc_rem_total_ms, 2),
                "throughput_rps": round(len(conc_rem_lats) / (conc_rem_total_ms / 1000.0), 2) if conc_rem_total_ms else 0.0,
                "p50_ms": round(_pct(s_cr, 50), 2),
                "p95_ms": round(_pct(s_cr, 95), 2),
                "p99_ms": round(_pct(s_cr, 99), 2),
                "error_rate": round(conc_rem_err / len(conc_rem_lats), 4) if conc_rem_lats else 0.0,
            },
        },
        "dev_calibration_validation": _summarize_split(dev_queries),
        "held_out_test": _summarize_split([q for q in queries if q.get("split") == "test"]),
        "telemetry_snapshot": telemetry.snapshot(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Document_Rag retrieval evaluation.")
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--seed-corpus", action="store_true")
    parser.add_argument("--inspect-signals", action="store_true")
    parser.add_argument("--compare-verifiers", action="store_true")
    parser.add_argument("--evaluate-faithfulness", action="store_true")
    parser.add_argument("--unassisted-claims", action="store_true")
    parser.add_argument("--benchmark-verifiers", action="store_true")
    parser.add_argument("--verifier-throttle", type=float, default=0.5)
    parser.add_argument(
        "--split",
        choices=["by-split", "calibration", "validation", "test", "all"],
        default="by-split",
    )
    args = parser.parse_args()

    try:
        if args.evaluate_faithfulness:
            report = asyncio.run(
                evaluate_answer_faithfulness(
                    split=args.split,
                    throttle_seconds=args.verifier_throttle,
                    use_explicit_claims=not args.unassisted_claims,
                )
            )
        elif args.benchmark_verifiers:
            report = asyncio.run(
                benchmark_verifier_efficiency(
                    k_top=max(args.k),
                    seed_corpus=args.seed_corpus,
                    throttle_seconds=args.verifier_throttle,
                )
            )
        elif args.compare_verifiers:
            report = asyncio.run(
                evaluate_verifier_pipelines(
                    k_top=max(args.k),
                    seed_corpus=args.seed_corpus,
                    split=args.split,
                    throttle_seconds=args.verifier_throttle,
                )
            )
        else:
            report = asyncio.run(
                evaluate(
                    k_values=args.k,
                    seed_corpus=args.seed_corpus,
                    inspect_signals=args.inspect_signals,
                    split=args.split,
                )
            )
    except Exception as exc:
        print(
            f"Evaluation pending: live PostgreSQL + pgvector database unavailable ({type(exc).__name__}: {exc}).",
            file=sys.stderr,
        )
        return 2

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
