import asyncio
from concurrent.futures import ThreadPoolExecutor
import inspect
import logging
import os
import threading
from typing import Dict, List, Optional
from langchain_core.embeddings import Embeddings
from app.core.config import settings

logger = logging.getLogger(__name__)

_LOCAL_MODEL_CACHE_LOCK = threading.Lock()
_LOCAL_MODEL_CACHE: Dict[str, Embeddings] = {}
_EXECUTOR_LOCK = threading.Lock()
_EMBEDDING_EXECUTOR: Optional[ThreadPoolExecutor] = None
_EMBEDDING_EXECUTOR_MAX_WORKERS: Optional[int] = None


def _get_embedding_executor(max_workers: Optional[int] = None) -> ThreadPoolExecutor:
    """Return a bounded ThreadPoolExecutor to prevent CPU/memory oversubscription."""
    global _EMBEDDING_EXECUTOR, _EMBEDDING_EXECUTOR_MAX_WORKERS
    if max_workers is not None:
        target_workers = max(1, max_workers)
    else:
        provider = (settings.EMBEDDING_MODEL_PROVIDER or "").lower()
        is_local = provider in ("huggingface", "hf", "fastembed", "local")
        cpu_cap = max(1, os.cpu_count() or 2)
        target_workers = max(
            1,
            min(settings.EMBEDDING_MAX_CONCURRENCY, cpu_cap)
            if is_local
            else settings.EMBEDDING_MAX_CONCURRENCY,
        )
    with _EXECUTOR_LOCK:
        if _EMBEDDING_EXECUTOR is None or _EMBEDDING_EXECUTOR_MAX_WORKERS != target_workers:
            if _EMBEDDING_EXECUTOR is not None:
                _EMBEDDING_EXECUTOR.shutdown(wait=False)
            _EMBEDDING_EXECUTOR = ThreadPoolExecutor(
                max_workers=target_workers,
                thread_name_prefix="rag-embed",
            )
            _EMBEDDING_EXECUTOR_MAX_WORKERS = target_workers
        return _EMBEDDING_EXECUTOR


def clear_embedding_model_cache() -> None:
    """Clear cached local embedding model instances (primarily for tests)."""
    with _LOCAL_MODEL_CACHE_LOCK:
        _LOCAL_MODEL_CACHE.clear()


class FastEmbedEmbeddings(Embeddings):
    """Local, offline, CPU-optimized embedding generation via ONNX runtime."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        try:
            from fastembed import TextEmbedding
            kwargs: Dict[str, object] = {"model_name": model_name}
            sig = inspect.signature(TextEmbedding.__init__)
            if "threads" in sig.parameters:
                kwargs["threads"] = max(1, min(settings.EMBEDDING_MAX_CONCURRENCY, os.cpu_count() or 2))
            self._model = TextEmbedding(**kwargs)
        except Exception as exc:
            logger.error(f"Failed to initialize FastEmbed: {exc}")
            raise

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        embeddings = list(self._model.embed(texts))
        return [e.tolist() for e in embeddings]

    def embed_query(self, text: str) -> List[float]:
        embedding = next(self._model.embed([text]))
        return embedding.tolist()


def get_embeddings_model() -> Embeddings:
    """Instantiate and return the configured vector embeddings model."""
    provider = settings.EMBEDDING_MODEL_PROVIDER.lower()

    if provider == "google":
        api_key = settings.GOOGLE_API_KEY.strip() if settings.GOOGLE_API_KEY else ""
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not configured in .env. Please add your Google Gemini API key."
            )
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
            output_dimensionality=settings.EMBEDDING_DIMENSION,
        )

    elif provider == "openai":
        api_key = settings.OPENAI_API_KEY.strip() if settings.OPENAI_API_KEY else ""
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not configured in .env. Please add your OpenAI API key."
            )
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=api_key,
            dimensions=settings.EMBEDDING_DIMENSION,
        )

    elif provider in ("huggingface", "hf", "fastembed", "local"):
        model_name = settings.HUGGINGFACE_EMBEDDING_MODEL or "BAAI/bge-base-en-v1.5"
        with _LOCAL_MODEL_CACHE_LOCK:
            cached = _LOCAL_MODEL_CACHE.get(model_name)
            if cached is not None:
                return cached
            try:
                model: Embeddings = FastEmbedEmbeddings(model_name=model_name)
            except Exception as exc:
                logger.warning(f"FastEmbed initialization error: {exc}. Trying fallback...")
                try:
                    from langchain_community.embeddings import HuggingFaceEmbeddings
                    model = HuggingFaceEmbeddings(
                        model_name=model_name,
                        model_kwargs={"device": "cpu"},
                        encode_kwargs={"normalize_embeddings": True},
                    )
                except Exception as e2:
                    raise RuntimeError(
                        f"Failed to load embedding model '{model_name}': {exc}; fallback error: {e2}"
                    )
            _LOCAL_MODEL_CACHE[model_name] = model
            return model

    else:
        raise ValueError(
            f"Unsupported EMBEDDING_MODEL_PROVIDER: {provider}. Choose 'google', 'openai', or 'huggingface'."
        )


class EmbeddingService:
    """Service wrapping batch embedding generation with thread-safe lazy initialization."""

    def __init__(self, embeddings_model: Optional[Embeddings] = None):
        self._model = embeddings_model
        self._model_lock = threading.Lock()

    @property
    def model(self) -> Embeddings:
        """Lazily initialize the embedding model once in a thread-safe manner."""
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = get_embeddings_model()
        return self._model

    def generate_embeddings(self, texts: List[str], batch_size: int = 50) -> List[List[float]]:
        """Generate vector embeddings for a list of strings in batches (synchronous)."""
        if not texts:
            return []

        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embeddings = self.model.embed_documents(batch)
            all_embeddings.extend(embeddings)

        return all_embeddings

    def generate_query_embedding(self, query: str) -> List[float]:
        """Generate vector embedding for a single search query (synchronous)."""
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")
        return self.model.embed_query(query)

    async def agenerate_embeddings(
        self, texts: List[str], batch_size: int = 50
    ) -> List[List[float]]:
        """Generate document embeddings off the asyncio event loop using a bounded pool."""
        if not texts:
            return []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _get_embedding_executor(),
            self.generate_embeddings,
            texts,
            batch_size,
        )

    async def agenerate_query_embedding(self, query: str) -> List[float]:
        """Generate query embedding off the asyncio event loop using a bounded pool."""
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _get_embedding_executor(),
            self.generate_query_embedding,
            query,
        )
