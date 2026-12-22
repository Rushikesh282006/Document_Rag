from dataclasses import dataclass, field
import logging
import re
import statistics
import time
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import bindparam, func, literal_column, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.document import Document, DocumentChunk, DocumentStatus
from app.schemas.rag import Citation
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)

_ENGLISH_REGCONFIG = literal_column("'english'::regconfig")
_SAFE_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_PGVECTOR_VERSION_CACHE: Dict[int, tuple[int, ...]] = {}
_VALID_ITERATIVE_SCAN_MODES = {"off", "relaxed_order", "strict_order"}


@dataclass(slots=True)
class ChunkProjection:
    """Lightweight chunk projection omitting embedding vectors and JSONB metadata."""

    id: uuid.UUID
    document_id: uuid.UUID
    user_id: uuid.UUID
    content: str
    page_number: Optional[int]


@dataclass(slots=True)
class ChunkDiagnostics:
    """Internal per-chunk retrieval diagnostics (never exposed in public API responses)."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: Optional[int]
    vector_rank: Optional[int] = None
    cosine_distance: Optional[float] = None
    keyword_rank: Optional[int] = None
    fts_score: Optional[float] = None
    rrf_score: float = 0.0


@dataclass(slots=True)
class RetrievalDiagnostics:
    """Internal query-level retrieval diagnostics for evaluation and benchmarking."""

    candidate_limit: int
    vector_candidates: int
    keyword_candidates: int
    used_keyword_or_fallback: bool = False
    used_exact_vector_fallback: bool = False
    pgvector_version: Optional[tuple[int, ...]] = None
    abstained: bool = False
    abstention_reason: Optional[str] = None
    best_cosine_distance: Optional[float] = None
    best_fts_score: Optional[float] = None
    best_rrf_score: Optional[float] = None
    distance_margin_median: Optional[float] = None
    timings_ms: Dict[str, float] = field(default_factory=dict)
    items: List[ChunkDiagnostics] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalResult:
    chunks: List["RetrievedChunk"]
    diagnostics: RetrievalDiagnostics


class RetrievedChunk:
    def __init__(
        self,
        chunk: Any,
        filename: str,
        score: float,
    ):
        self.chunk = chunk
        self.filename = filename
        self.score = score

    @property
    def citation(self) -> Citation:
        raw_chunk_id = getattr(self.chunk, "id", None)
        chunk_uuid: Optional[uuid.UUID] = None
        if isinstance(raw_chunk_id, uuid.UUID):
            chunk_uuid = raw_chunk_id
        elif isinstance(raw_chunk_id, str):
            try:
                chunk_uuid = uuid.UUID(raw_chunk_id)
            except ValueError:
                chunk_uuid = None
        return Citation(
            document_id=self.chunk.document_id,
            chunk_id=chunk_uuid,
            filename=self.filename,
            page_number=self.chunk.page_number,
            content_preview=(
                self.chunk.content[:200] + "..."
                if len(self.chunk.content) > 200
                else self.chunk.content
            ),
            score=round(self.score, 4),
        )


def _parse_version_tuple(version_str: Optional[str]) -> tuple[int, ...]:
    parts = re.findall(r"\d+", version_str or "")
    return tuple(int(p) for p in parts[:3]) if parts else (0, 0, 0)


def _build_sanitized_or_tsquery(query: str) -> Optional[str]:
    """Build a bounded, injection-safe OR tsquery string for recall fallback."""
    raw_tokens = _SAFE_TOKEN_RE.findall(query)
    seen: set[str] = set()
    selected: List[str] = []
    for tok in raw_tokens:
        lowered = tok.lower()
        if len(lowered) < 2:
            continue
        if lowered not in seen:
            seen.add(lowered)
            selected.append(tok)
        if len(selected) >= 8:
            break
    if not selected:
        return None
    return " | ".join(selected)


def _is_postgres_session(db: AsyncSession) -> bool:
    bind = getattr(db, "bind", None)
    dialect = getattr(bind, "dialect", None)
    return getattr(dialect, "name", None) == "postgresql"


class HybridRetrievalService:
    """Multi-tenant hybrid retrieval using pgvector cosine similarity and PostgreSQL FTS."""

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        candidate_multiplier: Optional[int] = None,
        min_candidates: Optional[int] = None,
        hnsw_ef_search: Optional[int] = None,
        hnsw_iterative_scan: Optional[str] = None,
        exact_fallback_threshold: Optional[int] = None,
        force_custom_plan: Optional[bool] = None,
        fts_rank_normalization: Optional[int] = None,
        abstention_enabled: Optional[bool] = None,
        max_cosine_distance: Optional[float] = None,
        lexical_rescue_max_distance: Optional[float] = None,
        min_primary_fts_score: Optional[float] = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.candidate_multiplier = (
            candidate_multiplier
            if candidate_multiplier is not None
            else settings.RRF_CANDIDATE_MULTIPLIER
        )
        self.min_candidates = (
            min_candidates if min_candidates is not None else settings.RRF_MIN_CANDIDATES
        )
        self.hnsw_ef_search = (
            hnsw_ef_search if hnsw_ef_search is not None else settings.HNSW_EF_SEARCH
        )
        scan_mode = (
            hnsw_iterative_scan
            if hnsw_iterative_scan is not None
            else settings.HNSW_ITERATIVE_SCAN
        )
        self.hnsw_iterative_scan = (
            scan_mode if scan_mode in _VALID_ITERATIVE_SCAN_MODES else "relaxed_order"
        )
        self.exact_fallback_threshold = (
            exact_fallback_threshold
            if exact_fallback_threshold is not None
            else settings.VECTOR_EXACT_FALLBACK_THRESHOLD
        )
        self.force_custom_plan = (
            force_custom_plan
            if force_custom_plan is not None
            else settings.VECTOR_FORCE_CUSTOM_PLAN
        )
        self.fts_rank_normalization = (
            fts_rank_normalization
            if fts_rank_normalization is not None
            else settings.FTS_RANK_NORMALIZATION
        )
        self.abstention_enabled = (
            abstention_enabled
            if abstention_enabled is not None
            else settings.RETRIEVAL_ABSTENTION_ENABLED
        )
        self.max_cosine_distance = (
            max_cosine_distance
            if max_cosine_distance is not None
            else settings.RETRIEVAL_MAX_COSINE_DISTANCE
        )
        self.lexical_rescue_max_distance = (
            lexical_rescue_max_distance
            if lexical_rescue_max_distance is not None
            else settings.RETRIEVAL_LEXICAL_RESCUE_MAX_DISTANCE
        )
        self.min_primary_fts_score = (
            min_primary_fts_score
            if min_primary_fts_score is not None
            else settings.RETRIEVAL_MIN_PRIMARY_FTS_SCORE
        )

    def compute_candidate_limit(self, top_k: int) -> int:
        return max(top_k * self.candidate_multiplier, self.min_candidates)

    def _base_filters(
        self,
        user_id: uuid.UUID,
        document_ids: Optional[List[uuid.UUID]],
    ) -> List[Any]:
        tenant_user_id = bindparam(
            "tenant_user_id",
            value=user_id,
            type_=DocumentChunk.user_id.type,
        )
        filters: List[Any] = [
            DocumentChunk.user_id == tenant_user_id,
            Document.user_id == tenant_user_id,
            Document.status == DocumentStatus.COMPLETED,
        ]
        if document_ids is not None:
            filters.append(DocumentChunk.document_id.in_(document_ids))
        return filters

    def build_vector_statement(
        self,
        user_id: uuid.UUID,
        query_embedding: List[float],
        limit: int,
        document_ids: Optional[List[uuid.UUID]] = None,
        use_exact: bool = False,
    ):
        safe_limit = max(1, int(limit))
        # Share one query_vector bindparam across SELECT and ORDER BY, and emit a literal
        # positive LIMIT so PostgreSQL generic prepared plans retain the true LIMIT count
        # and choose the HNSW index instead of assuming a 10% row fraction.
        query_vec_param = bindparam(
            "query_vector",
            value=query_embedding,
            type_=DocumentChunk.embedding.type,
        )
        vec_dist = DocumentChunk.embedding.cosine_distance(query_vec_param)
        distance_expr = vec_dist.label("cosine_distance")
        # Adding +0.0 disables HNSW index matching for this statement alone while keeping B-tree
        # tenant/document indexes active and avoiding session/tx enable_indexscan GUC mutations.
        order_expr = vec_dist + 0.0 if use_exact else vec_dist
        return (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.user_id,
                DocumentChunk.content,
                DocumentChunk.page_number,
                Document.filename,
                distance_expr,
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                *self._base_filters(user_id, document_ids),
                DocumentChunk.embedding.isnot(None),
            )
            .order_by(order_expr)
            .limit(literal_column(str(safe_limit)))
        )

    def build_keyword_statement(
        self,
        user_id: uuid.UUID,
        query: str,
        limit: int,
        document_ids: Optional[List[uuid.UUID]] = None,
        use_or_fallback: bool = False,
    ):
        safe_limit = max(1, int(limit))
        if use_or_fallback:
            or_expr = _build_sanitized_or_tsquery(query)
            if not or_expr:
                return None
            ts_query = func.to_tsquery(_ENGLISH_REGCONFIG, or_expr)
        else:
            ts_query = func.websearch_to_tsquery(_ENGLISH_REGCONFIG, query)

        fts_score_expr = func.ts_rank_cd(
            DocumentChunk.search_vector,
            ts_query,
            self.fts_rank_normalization,
        ).label("fts_score")

        return (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.user_id,
                DocumentChunk.content,
                DocumentChunk.page_number,
                Document.filename,
                fts_score_expr,
            )
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                *self._base_filters(user_id, document_ids),
                DocumentChunk.search_vector.op("@@")(ts_query),
            )
            .order_by(fts_score_expr.desc())
            .limit(literal_column(str(safe_limit)))
        )

    async def _get_pgvector_version(self, db: AsyncSession) -> Optional[tuple[int, ...]]:
        if not _is_postgres_session(db):
            return None
        bind_key = id(db.bind)
        if bind_key in _PGVECTOR_VERSION_CACHE:
            return _PGVECTOR_VERSION_CACHE[bind_key]
        ext_ver = (
            await db.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            )
        ).scalar_one_or_none()
        parsed = _parse_version_tuple(str(ext_ver) if ext_ver else None)
        _PGVECTOR_VERSION_CACHE[bind_key] = parsed
        return parsed

    async def _count_scoped_vectors(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        document_ids: Optional[List[uuid.UUID]],
        cap: Optional[int] = None,
    ) -> int:
        inner = (
            select(literal_column("1"))
            .select_from(DocumentChunk)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                *self._base_filters(user_id, document_ids),
                DocumentChunk.embedding.isnot(None),
            )
        )
        if cap is not None:
            inner = inner.limit(cap)
        subq = inner.subquery()
        return int((await db.execute(select(func.count()).select_from(subq))).scalar_one() or 0)

    def evaluate_confidence(
        self,
        has_candidates: bool,
        best_cosine_distance: Optional[float],
        best_fts_score: Optional[float],
        used_or_fallback: bool,
        allow_lexical_rescue: bool = True,
    ) -> tuple[bool, Optional[str], bool]:
        """Evaluate query confidence across vector-only and hybrid modes.

        Signal semantics:
        - best_cosine_distance: minimum pgvector cosine distance (1 - cosine_sim in [0, 2]);
          lower means tighter semantic similarity. Primary distance gate.
        - best_fts_score: maximum PostgreSQL ts_rank_cd(..., 32) in [0, 1); document-length
          normalized lexical rank score (not a cross-query probability).
        - primary_fts_hit: True only when non-OR websearch_to_tsquery returned a hit >=
          min_primary_fts_score within the caller's tenant/document scope.
        - RRF scores (rank-based 1/(k+rank)) are intentionally NOT gated here because
          rank-reciprocal sums are uncalibrated ordering scores rather than probabilities.
        """
        primary_fts_hit = (
            best_fts_score is not None
            and not used_or_fallback
            and best_fts_score >= self.min_primary_fts_score
        )
        if not self.abstention_enabled:
            return False, None, primary_fts_hit

        if not has_candidates:
            return True, "no_candidates", primary_fts_hit

        if best_cosine_distance is not None:
            if best_cosine_distance <= self.max_cosine_distance:
                return False, None, primary_fts_hit
            if (
                allow_lexical_rescue
                and primary_fts_hit
                and best_cosine_distance <= self.lexical_rescue_max_distance
            ):
                return False, None, primary_fts_hit
            return True, "insufficient_semantic_and_lexical_evidence", primary_fts_hit

        if not (allow_lexical_rescue and primary_fts_hit):
            return True, "insufficient_lexical_evidence", primary_fts_hit
        return False, None, primary_fts_hit

    async def _execute_vector_search(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        query_embedding: List[float],
        fetch_limit: int,
        document_ids: Optional[List[uuid.UUID]],
    ) -> tuple[List[Any], bool, Optional[tuple[int, ...]], Dict[str, float]]:
        t_vec_start = time.perf_counter()
        timings: Dict[str, float] = {
            "vector_scope_check_ms": 0.0,
            "vector_guc_setup_ms": 0.0,
            "vector_query_ms": 0.0,
            "vector_exact_fallback_ms": 0.0,
        }
        if document_ids is not None and len(document_ids) == 0:
            timings["vector_total_ms"] = round((time.perf_counter() - t_vec_start) * 1000.0, 3)
            return [], False, None, timings

        if not _is_postgres_session(db):
            t_q0 = time.perf_counter()
            vector_stmt = self.build_vector_statement(
                user_id=user_id,
                query_embedding=query_embedding,
                limit=fetch_limit,
                document_ids=document_ids,
                use_exact=False,
            )
            vector_res = await db.execute(vector_stmt)
            timings["vector_query_ms"] = round((time.perf_counter() - t_q0) * 1000.0, 3)
            timings["vector_total_ms"] = round((time.perf_counter() - t_vec_start) * 1000.0, 3)
            return list(vector_res.all()), False, None, timings

        pgvector_ver = await self._get_pgvector_version(db)

        # For small scoped sets (small tenants or selective document_ids), exact B-tree + cosine
        # sort guarantees 100% recall without HNSW post-filtering starvation.
        if self.exact_fallback_threshold > 0:
            t_cnt0 = time.perf_counter()
            cap = self.exact_fallback_threshold + 1
            scoped_count = await self._count_scoped_vectors(
                db, user_id, document_ids, cap=cap
            )
            timings["vector_scope_check_ms"] = round((time.perf_counter() - t_cnt0) * 1000.0, 3)
            if scoped_count <= self.exact_fallback_threshold:
                t_q0 = time.perf_counter()
                exact_stmt = self.build_vector_statement(
                    user_id=user_id,
                    query_embedding=query_embedding,
                    limit=fetch_limit,
                    document_ids=document_ids,
                    use_exact=True,
                )
                rows = list((await db.execute(exact_stmt)).all())
                timings["vector_query_ms"] = round((time.perf_counter() - t_q0) * 1000.0, 3)
                timings["vector_total_ms"] = round((time.perf_counter() - t_vec_start) * 1000.0, 3)
                return rows, True, pgvector_ver, timings

        ann_stmt = self.build_vector_statement(
            user_id=user_id,
            query_embedding=query_embedding,
            limit=fetch_limit,
            document_ids=document_ids,
            use_exact=False,
        )

        # Configure HNSW search GUCs inside a savepoint and restore prior values afterward:
        # - On exception, SAVEPOINT rollback restores GUCs and clears aborted tx state
        #   without masking the original database error.
        # - On success, set_config(..., prev, true) restores any caller-configured GUC
        #   value rather than wiping to the server default via RESET.
        t_guc_pre0 = time.perf_counter()
        set_iterative = bool(pgvector_ver and pgvector_ver >= (0, 8, 0))
        prev_ef = (
            await db.execute(text("SELECT current_setting('hnsw.ef_search', true)"))
        ).scalar_one_or_none()
        prev_iter = (
            (
                await db.execute(
                    text("SELECT current_setting('hnsw.iterative_scan', true)")
                )
            ).scalar_one_or_none()
            if set_iterative
            else None
        )
        prev_plan_mode = (
            (
                await db.execute(
                    text("SELECT current_setting('plan_cache_mode', true)")
                )
            ).scalar_one_or_none()
            if self.force_custom_plan
            else None
        )

        async with db.begin_nested():
            await db.execute(
                text("SELECT set_config('hnsw.ef_search', :val, true)"),
                {"val": str(int(self.hnsw_ef_search))},
            )
            if set_iterative:
                await db.execute(
                    text("SELECT set_config('hnsw.iterative_scan', :val, true)"),
                    {"val": self.hnsw_iterative_scan},
                )
            if self.force_custom_plan:
                await db.execute(
                    text("SELECT set_config('plan_cache_mode', 'force_custom_plan', true)")
                )
            t_q0 = time.perf_counter()
            rows = list((await db.execute(ann_stmt)).all())
            query_elapsed_ms = (time.perf_counter() - t_q0) * 1000.0
            timings["vector_query_ms"] = round(query_elapsed_ms, 3)

        # Restore exact pre-query transaction-local GUC values
        if prev_ef is not None and str(prev_ef) != "":
            await db.execute(
                text("SELECT set_config('hnsw.ef_search', :val, true)"),
                {"val": str(prev_ef)},
            )
        else:
            await db.execute(text("RESET hnsw.ef_search"))

        if set_iterative:
            if prev_iter is not None and str(prev_iter) != "":
                await db.execute(
                    text("SELECT set_config('hnsw.iterative_scan', :val, true)"),
                    {"val": str(prev_iter)},
                )
            else:
                await db.execute(text("RESET hnsw.iterative_scan"))

        if self.force_custom_plan:
            if prev_plan_mode is not None and str(prev_plan_mode) != "":
                await db.execute(
                    text("SELECT set_config('plan_cache_mode', :val, true)"),
                    {"val": str(prev_plan_mode)},
                )
            else:
                await db.execute(text("RESET plan_cache_mode"))
        timings["vector_guc_setup_ms"] = round(
            max(0.0, (time.perf_counter() - t_guc_pre0) * 1000.0 - query_elapsed_ms),
            3,
        )

        # Guard against ANN candidate pool exhaustion under selective filters
        used_exact_fallback = False
        if len(rows) < fetch_limit:
            t_fb0 = time.perf_counter()
            expected_min = await self._count_scoped_vectors(
                db, user_id, document_ids, cap=fetch_limit
            )
            if len(rows) < expected_min:
                exact_stmt = self.build_vector_statement(
                    user_id=user_id,
                    query_embedding=query_embedding,
                    limit=fetch_limit,
                    document_ids=document_ids,
                    use_exact=True,
                )
                rows = list((await db.execute(exact_stmt)).all())
                used_exact_fallback = True
            timings["vector_exact_fallback_ms"] = round((time.perf_counter() - t_fb0) * 1000.0, 3)

        timings["vector_total_ms"] = round((time.perf_counter() - t_vec_start) * 1000.0, 3)
        return rows, used_exact_fallback, pgvector_ver, timings

    @staticmethod
    def _row_to_projection(row: Any) -> tuple[ChunkProjection, str, Optional[float]]:
        """Normalize projected SQL row or ORM tuple into (ChunkProjection, filename, metric)."""
        if hasattr(row, "_mapping"):
            mapping = row._mapping
            if "DocumentChunk" in mapping:
                chunk_obj = mapping["DocumentChunk"]
                proj = ChunkProjection(
                    id=chunk_obj.id,
                    document_id=chunk_obj.document_id,
                    user_id=chunk_obj.user_id,
                    content=chunk_obj.content,
                    page_number=chunk_obj.page_number,
                )
                return proj, mapping["filename"], None
            proj = ChunkProjection(
                id=mapping["id"],
                document_id=mapping["document_id"],
                user_id=mapping["user_id"],
                content=mapping["content"],
                page_number=mapping["page_number"],
            )
            metric = mapping.get("cosine_distance")
            if metric is None:
                metric = mapping.get("fts_score")
            return proj, mapping["filename"], float(metric) if metric is not None else None

        # Tuple fallback for mocked tests: (ChunkOrProjection, filename[, metric])
        first = row[0]
        filename = row[1]
        metric = float(row[2]) if len(row) > 2 and row[2] is not None else None
        proj = ChunkProjection(
            id=first.id,
            document_id=first.document_id,
            user_id=first.user_id,
            content=first.content,
            page_number=first.page_number,
        )
        return proj, filename, metric

    async def search_vector_with_diagnostics(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        query: str,
        document_ids: Optional[List[uuid.UUID]] = None,
        top_k: int = 5,
    ) -> RetrievalResult:
        """Execute vector-only retrieval using the shared distance confidence gate."""
        normalized_query = (query or "").strip()
        if not normalized_query:
            raise ValueError("Query must not be empty or whitespace-only.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        t_total0 = time.perf_counter()
        if document_ids is not None and len(document_ids) == 0:
            return RetrievalResult(
                chunks=[],
                diagnostics=RetrievalDiagnostics(
                    candidate_limit=top_k,
                    vector_candidates=0,
                    keyword_candidates=0,
                    abstained=self.abstention_enabled,
                    abstention_reason="empty_document_scope" if self.abstention_enabled else None,
                    timings_ms={"total_ms": round((time.perf_counter() - t_total0) * 1000.0, 3)},
                ),
            )

        t_emb0 = time.perf_counter()
        query_embedding = await self.embedding_service.agenerate_query_embedding(normalized_query)
        embed_ms = round((time.perf_counter() - t_emb0) * 1000.0, 3)

        vector_matches, used_exact_fallback, pgvector_ver, vec_timings = (
            await self._execute_vector_search(
                db=db,
                user_id=user_id,
                query_embedding=query_embedding,
                fetch_limit=top_k,
                document_ids=document_ids,
            )
        )

        t_post0 = time.perf_counter()
        projected: List[tuple[int, ChunkProjection, str, Optional[float]]] = []
        for idx, row in enumerate(vector_matches):
            proj, fname, dist = self._row_to_projection(row)
            projected.append((idx, proj, fname, dist))
        projected.sort(key=lambda it: (it[3] if it[3] is not None else float("inf"), it[0]))

        results: List[RetrievedChunk] = []
        ordered_diagnostics: List[ChunkDiagnostics] = []
        for rank, (_, proj, fname, dist) in enumerate(projected[:top_k], start=1):
            sim_score = max(0.0, 1.0 - dist) if dist is not None else 0.0
            results.append(RetrievedChunk(chunk=proj, filename=fname, score=sim_score))
            ordered_diagnostics.append(
                ChunkDiagnostics(
                    chunk_id=proj.id,
                    document_id=proj.document_id,
                    filename=fname,
                    page_number=proj.page_number,
                    vector_rank=rank,
                    cosine_distance=dist,
                    rrf_score=0.0,
                )
            )

        distances = sorted(d.cosine_distance for d in ordered_diagnostics if d.cosine_distance is not None)
        best_cosine_distance = distances[0] if distances else None
        distance_margin_median = (
            round(statistics.median(distances) - distances[0], 6)
            if len(distances) >= 2
            else None
        )
        abstained, abstention_reason, _ = self.evaluate_confidence(
            has_candidates=bool(ordered_diagnostics),
            best_cosine_distance=best_cosine_distance,
            best_fts_score=None,
            used_or_fallback=False,
            allow_lexical_rescue=False,
        )
        post_ms = round((time.perf_counter() - t_post0) * 1000.0, 3)
        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 3)

        diagnostics = RetrievalDiagnostics(
            candidate_limit=top_k,
            vector_candidates=len(vector_matches),
            keyword_candidates=0,
            used_keyword_or_fallback=False,
            used_exact_vector_fallback=used_exact_fallback,
            pgvector_version=pgvector_ver,
            abstained=abstained,
            abstention_reason=abstention_reason,
            best_cosine_distance=best_cosine_distance,
            best_fts_score=None,
            best_rrf_score=None,
            distance_margin_median=distance_margin_median,
            timings_ms={
                "query_embedding_ms": embed_ms,
                **vec_timings,
                "postprocess_ms": post_ms,
                "total_ms": total_ms,
            },
            items=ordered_diagnostics,
        )
        return RetrievalResult(chunks=results, diagnostics=diagnostics)

    async def search_with_diagnostics(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        query: str,
        document_ids: Optional[List[uuid.UUID]] = None,
        top_k: int = 5,
        rrf_k: Optional[int] = None,
    ) -> RetrievalResult:
        """Perform multi-tenant hybrid search with RRF and return internal diagnostics."""
        normalized_query = (query or "").strip()
        if not normalized_query:
            raise ValueError("Query must not be empty or whitespace-only.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        t_total0 = time.perf_counter()
        effective_rrf_k = rrf_k if rrf_k is not None else settings.RRF_K
        fetch_limit = self.compute_candidate_limit(top_k)

        if document_ids is not None and len(document_ids) == 0:
            return RetrievalResult(
                chunks=[],
                diagnostics=RetrievalDiagnostics(
                    candidate_limit=fetch_limit,
                    vector_candidates=0,
                    keyword_candidates=0,
                    abstained=self.abstention_enabled,
                    abstention_reason="empty_document_scope" if self.abstention_enabled else None,
                    timings_ms={"total_ms": round((time.perf_counter() - t_total0) * 1000.0, 3)},
                ),
            )

        # 1. Generate query embedding without blocking the asyncio event loop
        t_emb0 = time.perf_counter()
        query_embedding = await self.embedding_service.agenerate_query_embedding(
            normalized_query
        )
        embed_ms = round((time.perf_counter() - t_emb0) * 1000.0, 3)

        # 2. Vector similarity search
        vector_matches, used_exact_fallback, pgvector_ver, vec_timings = (
            await self._execute_vector_search(
                db=db,
                user_id=user_id,
                query_embedding=query_embedding,
                fetch_limit=fetch_limit,
                document_ids=document_ids,
            )
        )

        # 3. PostgreSQL Full-Text Search against generated search_vector
        t_kw0 = time.perf_counter()
        keyword_stmt = self.build_keyword_statement(
            user_id=user_id,
            query=normalized_query,
            limit=fetch_limit,
            document_ids=document_ids,
            use_or_fallback=False,
        )
        keyword_matches = list((await db.execute(keyword_stmt)).all())
        keyword_primary_ms = round((time.perf_counter() - t_kw0) * 1000.0, 3)

        # Ranked & bounded OR-tsquery fallback (never unranked ILIKE)
        used_or_fallback = False
        keyword_or_fallback_ms = 0.0
        if not keyword_matches:
            fallback_stmt = self.build_keyword_statement(
                user_id=user_id,
                query=normalized_query,
                limit=fetch_limit,
                document_ids=document_ids,
                use_or_fallback=True,
            )
            if fallback_stmt is not None:
                used_or_fallback = True
                t_fb_kw0 = time.perf_counter()
                keyword_matches = list((await db.execute(fallback_stmt)).all())
                keyword_or_fallback_ms = round((time.perf_counter() - t_fb_kw0) * 1000.0, 3)

        # 4. Reciprocal Rank Fusion (RRF) deduplicated by chunk.id
        # Re-sort vector candidates by exact cosine_distance ascending before assigning
        # vector_rank (required when pgvector hnsw.iterative_scan='relaxed_order' returns
        # iterative scan batches out of strict global distance order).
        t_rrf0 = time.perf_counter()
        projected_vector: List[tuple[int, ChunkProjection, str, Optional[float]]] = []
        for idx, row in enumerate(vector_matches):
            proj, filename, distance = self._row_to_projection(row)
            projected_vector.append((idx, proj, filename, distance))
        projected_vector.sort(
            key=lambda item: (item[3] if item[3] is not None else float("inf"), item[0])
        )

        chunk_map: Dict[uuid.UUID, tuple[ChunkProjection, str]] = {}
        diag_map: Dict[uuid.UUID, ChunkDiagnostics] = {}

        for rank, (_, proj, filename, distance) in enumerate(projected_vector, start=1):
            chunk_map[proj.id] = (proj, filename)
            diag = diag_map.get(proj.id)
            if diag is None:
                diag = ChunkDiagnostics(
                    chunk_id=proj.id,
                    document_id=proj.document_id,
                    filename=filename,
                    page_number=proj.page_number,
                )
                diag_map[proj.id] = diag
            diag.vector_rank = rank
            diag.cosine_distance = distance
            diag.rrf_score += 1.0 / (effective_rrf_k + rank)

        for rank, row in enumerate(keyword_matches, start=1):
            proj, filename, fts_score = self._row_to_projection(row)
            chunk_map[proj.id] = (proj, filename)
            diag = diag_map.get(proj.id)
            if diag is None:
                diag = ChunkDiagnostics(
                    chunk_id=proj.id,
                    document_id=proj.document_id,
                    filename=filename,
                    page_number=proj.page_number,
                )
                diag_map[proj.id] = diag
            diag.keyword_rank = rank
            diag.fts_score = fts_score
            diag.rrf_score += 1.0 / (effective_rrf_k + rank)

        sorted_chunk_ids = sorted(
            diag_map.keys(),
            key=lambda cid: diag_map[cid].rrf_score,
            reverse=True,
        )[:top_k]

        results: List[RetrievedChunk] = []
        ordered_diagnostics: List[ChunkDiagnostics] = []
        for cid in sorted_chunk_ids:
            proj, filename = chunk_map[cid]
            diag = diag_map[cid]
            results.append(RetrievedChunk(chunk=proj, filename=filename, score=diag.rrf_score))
            ordered_diagnostics.append(diag)

        distances = sorted(
            d.cosine_distance for d in ordered_diagnostics if d.cosine_distance is not None
        )
        fts_scores = [d.fts_score for d in ordered_diagnostics if d.fts_score is not None]
        best_cosine_distance = distances[0] if distances else None
        best_fts_score = max(fts_scores) if fts_scores else None
        best_rrf_score = max((d.rrf_score for d in ordered_diagnostics), default=None)
        distance_margin_median = (
            round(statistics.median(distances) - distances[0], 6)
            if len(distances) >= 2
            else None
        )

        abstained, abstention_reason, _ = self.evaluate_confidence(
            has_candidates=bool(ordered_diagnostics),
            best_cosine_distance=best_cosine_distance,
            best_fts_score=best_fts_score,
            used_or_fallback=used_or_fallback,
            allow_lexical_rescue=True,
        )
        rrf_fusion_ms = round((time.perf_counter() - t_rrf0) * 1000.0, 3)
        total_ms = round((time.perf_counter() - t_total0) * 1000.0, 3)

        diagnostics = RetrievalDiagnostics(
            candidate_limit=fetch_limit,
            vector_candidates=len(vector_matches),
            keyword_candidates=len(keyword_matches),
            used_keyword_or_fallback=used_or_fallback,
            used_exact_vector_fallback=used_exact_fallback,
            pgvector_version=pgvector_ver,
            abstained=abstained,
            abstention_reason=abstention_reason,
            best_cosine_distance=best_cosine_distance,
            best_fts_score=best_fts_score,
            best_rrf_score=best_rrf_score,
            distance_margin_median=distance_margin_median,
            timings_ms={
                "query_embedding_ms": embed_ms,
                **vec_timings,
                "keyword_primary_ms": keyword_primary_ms,
                "keyword_or_fallback_ms": keyword_or_fallback_ms,
                "rrf_fusion_ms": rrf_fusion_ms,
                "total_ms": total_ms,
            },
            items=ordered_diagnostics,
        )
        return RetrievalResult(chunks=results, diagnostics=diagnostics)

    async def search(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        query: str,
        document_ids: Optional[List[uuid.UUID]] = None,
        top_k: int = 5,
        rrf_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Perform multi-tenant hybrid search using Reciprocal Rank Fusion (RRF)."""
        result = await self.search_with_diagnostics(
            db=db,
            user_id=user_id,
            query=query,
            document_ids=document_ids,
            top_k=top_k,
            rrf_k=rrf_k,
        )
        return result.chunks
