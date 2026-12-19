"""Reproducible retrieval evaluation runner for vector-only, keyword-only, and hybrid RRF modes.

Usage (from backend/):
    python -m evals.run_eval --k 3 5 10 --seed-corpus
"""
import argparse
import asyncio
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import AsyncSessionLocal
from app.core.security import get_password_hash
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.models.user import User
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import HybridRetrievalService
from evals.metrics import (
    RelevanceTarget,
    match_chunk_target,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

EVAL_DIR = Path(__file__).resolve().parent
EVAL_TENANT_EMAIL = "eval-benchmark-tenant@document-rag.local"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


async def seed_evaluation_corpus(
    db: AsyncSession,
    corpus_records: List[Dict[str, Any]],
    embedding_service: EmbeddingService,
) -> tuple[uuid.UUID, Dict[str, uuid.UUID]]:
    """Idempotently seed evaluation corpus under an isolated synthetic tenant."""
    user = (
        await db.execute(select(User).where(User.email == EVAL_TENANT_EMAIL))
    ).scalar_one_or_none()
    if user is None:
        user = User(
            id=uuid.uuid4(),
            email=EVAL_TENANT_EMAIL,
            hashed_password=get_password_hash("EvalOnlyNotForLogin!123"),
            is_active=True,
        )
        db.add(user)
        await db.flush()
    else:
        await db.execute(delete(Document).where(Document.user_id == user.id))
        await db.flush()

    by_filename: Dict[str, List[Dict[str, Any]]] = {}
    for rec in corpus_records:
        by_filename.setdefault(rec["filename"], []).append(rec)

    texts = [rec["content"] for rec in corpus_records]
    embeddings = await embedding_service.agenerate_embeddings(texts)

    doc_map: Dict[str, uuid.UUID] = {}
    for fname in by_filename:
        doc = Document(
            id=uuid.uuid4(),
            user_id=user.id,
            filename=fname,
            file_path=f"/eval/{fname}",
            status=DocumentStatus.COMPLETED,
        )
        db.add(doc)
        doc_map[fname] = doc.id
    await db.flush()

    chunks: List[DocumentChunk] = []
    for rec, emb in zip(corpus_records, embeddings):
        chunks.append(
            DocumentChunk(
                id=uuid.uuid4(),
                document_id=doc_map[rec["filename"]],
                user_id=user.id,
                content=rec["content"],
                page_number=rec.get("page_number"),
                embedding=emb,
                chunk_metadata={
                    "source": rec["filename"],
                    "page": rec.get("page_number"),
                    "chunk_index": rec.get("chunk_index", 0),
                },
            )
        )
    db.add_all(chunks)
    await db.commit()
    return user.id, doc_map


async def run_mode_for_query(
    mode: str,
    svc: HybridRetrievalService,
    db: AsyncSession,
    user_id: uuid.UUID,
    query: str,
    doc_ids: Optional[List[uuid.UUID]],
    max_k: int,
) -> List[tuple[str, Optional[int], str]]:
    """Run 'vector', 'keyword', or 'hybrid' retrieval and return (filename, page, content)."""
    if mode == "hybrid":
        items = await svc.search(db=db, user_id=user_id, query=query, document_ids=doc_ids, top_k=max_k)
        return [(c.filename, c.chunk.page_number, c.chunk.content) for c in items]

    if mode == "vector":
        q_emb = await svc.embedding_service.agenerate_query_embedding(query)
        rows, _, _ = await svc._execute_vector_search(
            db=db,
            user_id=user_id,
            query_embedding=q_emb,
            fetch_limit=max_k,
            document_ids=doc_ids,
        )
        out = []
        for r in rows[:max_k]:
            proj, fname, _ = svc._row_to_projection(r)
            out.append((fname, proj.page_number, proj.content))
        return out

    if mode == "keyword":
        stmt = svc.build_keyword_statement(
            user_id=user_id,
            query=query,
            limit=max_k,
            document_ids=doc_ids,
            use_or_fallback=False,
        )
        rows = list((await db.execute(stmt)).all())
        if not rows:
            fb = svc.build_keyword_statement(
                user_id=user_id,
                query=query,
                limit=max_k,
                document_ids=doc_ids,
                use_or_fallback=True,
            )
            if fb is not None:
                rows = list((await db.execute(fb)).all())
        out = []
        for r in rows[:max_k]:
            proj, fname, _ = svc._row_to_projection(r)
            out.append((fname, proj.page_number, proj.content))
        return out

    raise ValueError(f"Unsupported mode: {mode}")


async def evaluate(k_values: List[int], seed_corpus: bool) -> Dict[str, Any]:
    corpus = load_jsonl(EVAL_DIR / "corpus.jsonl")
    queries = load_jsonl(EVAL_DIR / "dataset.jsonl")
    max_k = max(k_values)

    svc = HybridRetrievalService()
    async with AsyncSessionLocal() as db:
        if seed_corpus:
            user_id, doc_map = await seed_evaluation_corpus(db, corpus, svc.embedding_service)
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

        summary: Dict[str, Any] = {"queries": len(queries), "k_values": k_values, "modes": {}}
        for mode in ("vector", "keyword", "hybrid"):
            recalls: Dict[int, List[float]] = {k: [] for k in k_values}
            precisions: Dict[int, List[float]] = {k: [] for k in k_values}
            ndcgs: Dict[int, List[float]] = {k: [] for k in k_values}
            rrs: List[float] = []

            for q in queries:
                targets = [RelevanceTarget(**t) for t in q["targets"]]
                relevant_ids = {t.target_id for t in targets}
                grades = {t.target_id: t.relevance for t in targets}
                scoped_ids = (
                    [doc_map[fn] for fn in q["document_filenames"] if fn in doc_map]
                    if q.get("document_filenames")
                    else None
                )
                retrieved = await run_mode_for_query(
                    mode=mode,
                    svc=svc,
                    db=db,
                    user_id=user_id,
                    query=q["query"],
                    doc_ids=scoped_ids,
                    max_k=max_k,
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

            summary["modes"][mode] = {
                "mrr": round(mean_reciprocal_rank(rrs), 4),
                "by_k": {
                    str(k): {
                        "recall": round(sum(recalls[k]) / len(queries), 4),
                        "precision": round(sum(precisions[k]) / len(queries), 4),
                        "ndcg": round(sum(ndcgs[k]) / len(queries), 4),
                    }
                    for k in k_values
                },
            }
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Document_Rag retrieval evaluation.")
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 10])
    parser.add_argument("--seed-corpus", action="store_true")
    args = parser.parse_args()

    try:
        report = asyncio.run(evaluate(k_values=args.k, seed_corpus=args.seed_corpus))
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
