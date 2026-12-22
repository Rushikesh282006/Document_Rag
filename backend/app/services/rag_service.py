import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from typing import Any, List, Optional
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.schemas.rag import Citation, QueryRequest, QueryResponse
from app.services.llm_service import get_llm
from app.services.retrieval_service import HybridRetrievalService, RetrievedChunk
from app.services.verification_service import (
    ClaimFaithfulnessVerifier,
    CrossEncoderReranker,
    EvidenceVerifierService,
    OUTCOME_SELECTIVE_SKIPPED,
    _invoke_with_fallback,
    get_verifier_telemetry,
    should_run_remote_verification,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise, reliable AI assistant answering questions based on the user's uploaded documents.
Use ONLY the provided context snippets below to answer the user's question.
Always provide inline citations where appropriate using the exact format: [Source: <filename>, Page: <page_number>].
If the provided context does not contain the information required to answer the question, clearly state: "I could not find the relevant information in your uploaded documents."
Do not speculate or extrapolate beyond what is documented."""


def _extract_text(content: Any) -> str:
    """Robustly extract plain text from string, list of parts/dicts, or structured objects."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(item.get("text", ""))
        return "".join(parts)
    if isinstance(content, dict):
        return content.get("text", "")
    return str(content or "")


_ABSTENTION_MESSAGE = "I could not find the relevant information in your uploaded documents."


class RAGService:
    """Service to orchestrate hybrid retrieval, two-stage verification, and streaming/non-streaming LLM generation."""

    def __init__(
        self,
        retrieval_service: Optional[HybridRetrievalService] = None,
        evidence_verifier: Optional[EvidenceVerifierService] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        claim_verifier: Optional[ClaimFaithfulnessVerifier] = None,
        verification_mode: Optional[str] = None,
    ):
        self.retrieval_service = retrieval_service or HybridRetrievalService()
        self.verification_mode = (
            (verification_mode if verification_mode is not None else settings.VERIFICATION_MODE)
            .strip()
            .lower()
        )
        self.evidence_verifier = (
            evidence_verifier
            if evidence_verifier is not None
            else (
                EvidenceVerifierService()
                if (settings.EVIDENCE_VERIFIER_ENABLED and self.verification_mode != "local_only")
                else None
            )
        )
        use_local_stage1 = (
            reranker is not None
            or settings.CROSS_ENCODER_RERANK_ENABLED
            or self.verification_mode in ("two_stage", "local_only")
        )
        self.reranker = (
            reranker
            if reranker is not None
            else (
                CrossEncoderReranker(backend="local")
                if use_local_stage1
                else None
            )
        )
        self.claim_verifier = (
            claim_verifier
            if claim_verifier is not None
            else (
                ClaimFaithfulnessVerifier()
                if settings.ANSWER_FAITHFULNESS_CHECK_ENABLED
                else None
            )
        )

    async def _retrieve_and_verify(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        request: QueryRequest,
    ) -> Optional[List[RetrievedChunk]]:
        """Run tenant-scoped hybrid retrieval, optional Stage-1 pruning, and Stage-2 NLI verification."""
        retrieval_result = await self.retrieval_service.search_with_diagnostics(
            db=db,
            user_id=user_id,
            query=request.query,
            document_ids=request.document_ids,
            top_k=request.top_k,
        )
        retrieved_chunks = retrieval_result.chunks
        if not retrieved_chunks or retrieval_result.diagnostics.abstained:
            return None

        # Stage 1: Fast local cross-encoder prunes distractors (never overrides downstream NLI)
        if self.reranker is not None:
            rerank_res = await self.reranker.score_and_filter(
                query=request.query,
                chunks=retrieved_chunks,
            )
            if rerank_res.abstained or not rerank_res.chunks:
                return None
            retrieved_chunks = rerank_res.chunks

        if self.verification_mode == "local_only":
            return retrieved_chunks

        # Stage 2: Remote NLI entailment & contradiction verifier on scoped (and Stage-1 pruned) chunks
        if self.evidence_verifier is not None:
            run_remote, _ = should_run_remote_verification(
                diagnostics=retrieval_result.diagnostics,
                chunks=retrieved_chunks,
                verification_mode=self.verification_mode,
            )
            if run_remote:
                scope_docs = (
                    ",".join(str(d) for d in sorted(request.document_ids))
                    if request.document_ids is not None
                    else "all"
                )
                verify_res = await self.evidence_verifier.verify(
                    query=request.query,
                    chunks=retrieved_chunks,
                    tenant_id=str(user_id),
                    document_scope=scope_docs,
                )
                if verify_res.abstained or not verify_res.supported_chunks:
                    return None
                retrieved_chunks = verify_res.supported_chunks
            else:
                get_verifier_telemetry().record(
                    "evidence_verifier",
                    OUTCOME_SELECTIVE_SKIPPED,
                    0.0,
                    len(retrieved_chunks),
                    "selective_policy",
                )

        return retrieved_chunks

    def _build_context_and_citations(
        self, retrieved_chunks: List[RetrievedChunk]
    ) -> tuple[str, List[Citation]]:
        """Construct the formatted context string and citations list."""
        context_parts: List[str] = []
        citations: List[Citation] = []

        for item in retrieved_chunks:
            page_info = f"Page {item.chunk.page_number}" if item.chunk.page_number else "Page N/A"
            header = f"[Source: {item.filename}, {page_info}]"
            context_parts.append(f"{header}\n{item.chunk.content}")
            citations.append(item.citation)

        context_str = "\n\n---\n\n".join(context_parts)
        return context_str, citations

    async def generate_response(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        request: QueryRequest,
    ) -> QueryResponse:
        """Non-streaming query execution with bounded timeout, retries, and optional claim check."""
        verified_chunks = await self._retrieve_and_verify(
            db=db,
            user_id=user_id,
            request=request,
        )
        if not verified_chunks:
            return QueryResponse(
                query=request.query,
                answer=_ABSTENTION_MESSAGE,
                citations=[],
            )

        context_str, citations = self._build_context_and_citations(verified_chunks)
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=f"Context from documents:\n{context_str}\n\nQuestion: {request.query}"
            ),
        ]

        try:
            response, _, _, _ = await _invoke_with_fallback(
                lambda: get_llm(),
                None,
                messages,
                timeout_seconds=settings.ANSWER_LLM_TIMEOUT_SECONDS,
                max_retries=1,
                fallback_provider=settings.VERIFIER_FALLBACK_PROVIDER,
            )
            answer_text = _extract_text(response.content)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Answer generation failed cleanly (%s); returning safe abstention.",
                type(exc).__name__,
            )
            return QueryResponse(
                query=request.query,
                answer=_ABSTENTION_MESSAGE,
                citations=[],
            )

        if self.claim_verifier is not None:
            emitted = [c.model_dump(mode="json") for c in citations]
            faith_res = await self.claim_verifier.verify_answer(
                query=request.query,
                generated_answer=answer_text,
                chunks=verified_chunks,
                emitted_citations=emitted,
            )
            if not faith_res.answer_faithful or faith_res.failed_closed:
                return QueryResponse(
                    query=request.query,
                    answer=_ABSTENTION_MESSAGE,
                    citations=[],
                )
            if faith_res.supporting_chunk_indices:
                citations = [
                    verified_chunks[i].citation
                    for i in faith_res.supporting_chunk_indices
                    if 0 <= i < len(verified_chunks)
                ]

        return QueryResponse(
            query=request.query,
            answer=answer_text,
            citations=citations,
        )

    async def stream_rag_response(
        self,
        db: AsyncSession,
        user_id: uuid.UUID,
        request: QueryRequest,
    ) -> AsyncGenerator[str, None]:
        """Stream RAG response tokens via SSE; never retries after any token has been delivered."""
        yielded_any_token = False
        try:
            verified_chunks = await self._retrieve_and_verify(
                db=db,
                user_id=user_id,
                request=request,
            )
            if not verified_chunks:
                sources_payload = json.dumps({"citations": []})
                yield f"event: sources\ndata: {sources_payload}\n\n"

                msg_payload = json.dumps({"token": _ABSTENTION_MESSAGE})
                yield f"event: token\ndata: {msg_payload}\n\n"

                done_payload = json.dumps({"status": "completed"})
                yield f"event: end\ndata: {done_payload}\n\n"
                return

            context_str, citations = self._build_context_and_citations(verified_chunks)

            citations_dict = [c.model_dump(mode="json") for c in citations]
            sources_payload = json.dumps({"citations": citations_dict})
            yield f"event: sources\ndata: {sources_payload}\n\n"

            messages = [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(
                    content=f"Context from documents:\n{context_str}\n\nQuestion: {request.query}"
                ),
            ]

            llm = get_llm()
            stream_iter = llm.astream(messages)
            stream_deadline = asyncio.get_running_loop().time() + settings.ANSWER_LLM_TIMEOUT_SECONDS
            while True:
                remaining = stream_deadline - asyncio.get_running_loop().time()
                if remaining <= 0.0:
                    raise asyncio.TimeoutError("Streaming generation deadline exceeded")
                try:
                    chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
                except StopAsyncIteration:
                    break
                token_text = _extract_text(chunk.content)
                if token_text:
                    # Once any content token is delivered, retries are strictly prohibited to prevent duplicate partial streams.
                    yielded_any_token = True
                    token_payload = json.dumps({"token": token_text})
                    yield f"event: token\ndata: {token_payload}\n\n"

            done_payload = json.dumps({"status": "completed"})
            yield f"event: end\ndata: {done_payload}\n\n"

        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Error streaming RAG response for user %s (partial_output=%s)",
                user_id,
                yielded_any_token,
            )
            err_payload = json.dumps(
                {"error": "An internal error occurred while generating the response."}
            )
            yield f"event: error\ndata: {err_payload}\n\n"
