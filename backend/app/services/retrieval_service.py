from dataclasses import dataclass, field
import logging
import re
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import func, literal_column, select, text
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
        return Citation(
            document_id=self.chunk.document_id,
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
        fts_rank_normalization: Optional[int] = None,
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
        self.fts_rank_normalization = (
            fts_rank_normalization
            if fts_rank_normalization is not None
            else settings.FTS_RANK_NORMALIZATION
        )

    def compute_candidate_limit(self, top_k: int) -> int:
        return max(top_k * self.candidate_multiplier, self.min_candidates)

    def _base_filters(
        self,
        user_id: uuid.UUID,
        document_ids: Optional[List[uuid.UUID]],
    ) -> List[Any]:
        filters: List[Any] = [
            DocumentChunk.user_id == user_id,
            Document.user_id == user_id,
            Document.status == DocumentStatus.COMPLETED,
        ]
        if document_ids:
            filters.append(DocumentChunk.document_id.in_(document_ids))
        return filters

    def build_vector_statement(
        self,
        user_id: uuid.UUID,
        query_embedding: List[float],
        limit: int,
        document_ids: Optional[List[uuid.UUID]] = None,
    ):
        distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding).label(
            "cosine_distance"
        )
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
            .order_by(DocumentChunk.embedding.cosine_distance(query_embedding))
            .limit(limit)
        )

    def build_keyword_statement(
        self,
        user_id: uuid.UUID,
        query: str,
        limit: int,
        document_ids: Optional[List[uuid.UUID]] = None,
        use_or_fallback: bool = False,
    ):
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
            .limit(limit)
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
    ) -> int:
        count_stmt = (
            select(func.count())
            .select_from(DocumentChunk)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                *self._base_filters(user_id, document_ids),
                DocumentChunk.embedding.isnot(None),
            )
        )
        return int((await db.execute(count_stmt)).scalar_one() or 0)

    async def _execute_vector_search(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        query_embedding: List[float],
        fetch_limit: int,
        document_ids: Optional[List[uuid.UUID]],
    ) -> tuple[List[Any], bool, Optional[tuple[int, ...]]]:
        vector_stmt = self.build_vector_statement(
            user_id=user_id,
            query_embedding=query_embedding,
            limit=fetch_limit,
            document_ids=document_ids,
        )

        if not _is_postgres_session(db):
            vector_res = await db.execute(vector_stmt)
            return list(vector_res.all()), False, None

        pgvector_ver = await self._get_pgvector_version(db)
        use_exact_only = False
        if document_ids and self.exact_fallback_threshold > 0:
            scoped_count = await self._count_scoped_vectors(db, user_id, document_ids)
            if scoped_count <= self.exact_fallback_threshold:
                use_exact_only = True

        if use_exact_only:
            async with db.begin_nested():
                await db.execute(text("SET LOCAL enable_indexscan = off"))
                rows = list((await db.execute(vector_stmt)).all())
            return rows, True, pgvector_ver

        # Configure HNSW search parameters safely for filtered multi-tenant ANN search
        async with db.begin_nested():
            await db.execute(
                text(f"SET LOCAL hnsw.ef_search = {int(self.hnsw_ef_search)}")
            )
            if pgvector_ver and pgvector_ver >= (0, 8, 0):
                await db.execute(
                    text(f"SET LOCAL hnsw.iterative_scan = '{self.hnsw_iterative_scan}'")
                )
            rows = list((await db.execute(vector_stmt)).all())

        # Guard against ANN candidate pool exhaustion under selective filters (especially pgvector < 0.8)
        used_exact_fallback = False
        if len(rows) < fetch_limit:
            total_available = await self._count_scoped_vectors(db, user_id, document_ids)
            expected_min = min(fetch_limit, total_available)
            if len(rows) < expected_min:
                async with db.begin_nested():
                    await db.execute(text("SET LOCAL enable_indexscan = off"))
                    rows = list((await db.execute(vector_stmt)).all())
                used_exact_fallback = True

        return rows, used_exact_fallback, pgvector_ver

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

        effective_rrf_k = rrf_k if rrf_k is not None else settings.RRF_K
        fetch_limit = self.compute_candidate_limit(top_k)

        # 1. Generate query embedding without blocking the asyncio event loop
        query_embedding = await self.embedding_service.agenerate_query_embedding(
            normalized_query
        )

        # 2. Vector similarity search
        vector_matches, used_exact_fallback, pgvector_ver = await self._execute_vector_search(
            db=db,
            user_id=user_id,
            query_embedding=query_embedding,
            fetch_limit=fetch_limit,
            document_ids=document_ids,
        )

        # 3. PostgreSQL Full-Text Search against generated search_vector
        keyword_stmt = self.build_keyword_statement(
            user_id=user_id,
            query=normalized_query,
            limit=fetch_limit,
            document_ids=document_ids,
            use_or_fallback=False,
        )
        keyword_matches = list((await db.execute(keyword_stmt)).all())

        # Ranked & bounded OR-tsquery fallback (never unranked ILIKE)
        used_or_fallback = False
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
                keyword_matches = list((await db.execute(fallback_stmt)).all())

        # 4. Reciprocal Rank Fusion (RRF) deduplicated by chunk.id
        chunk_map: Dict[uuid.UUID, tuple[ChunkProjection, str]] = {}
        diag_map: Dict[uuid.UUID, ChunkDiagnostics] = {}

        for rank, row in enumerate(vector_matches, start=1):
            proj, filename, distance = self._row_to_projection(row)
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

        diagnostics = RetrievalDiagnostics(
            candidate_limit=fetch_limit,
            vector_candidates=len(vector_matches),
            keyword_candidates=len(keyword_matches),
            used_keyword_or_fallback=used_or_fallback,
            used_exact_vector_fallback=used_exact_fallback,
            pgvector_version=pgvector_ver,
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
