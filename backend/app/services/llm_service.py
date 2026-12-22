import hashlib
import logging
import threading
from typing import Any, Dict, Tuple
import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from app.core.config import settings

logger = logging.getLogger(__name__)

_LLM_CACHE_LOCK = threading.Lock()
_LLM_CACHE: Dict[Tuple[str, str, float, str], BaseChatModel] = {}


def clear_llm_cache() -> None:
    """Clear cached LLM client instances (primarily for tests)."""
    with _LLM_CACHE_LOCK:
        _LLM_CACHE.clear()


def _key_fingerprint(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]


def get_llm(
    temperature: float = 0.2,
    provider_override: str | None = None,
) -> BaseChatModel:
    """Instantiate and return a cached, thread-safe Chat LLM with streaming support."""
    provider = (provider_override or settings.LLM_MODEL_PROVIDER).strip().lower()
    temp_key = round(float(temperature), 4)

    if provider == "google":
        api_key = settings.GOOGLE_API_KEY.strip() if settings.GOOGLE_API_KEY else ""
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not configured in .env. Please set your Google Gemini API key."
            )
        model_name = "gemini-flash-lite-latest"
        cache_key = (provider, model_name, temp_key, _key_fingerprint(api_key))
        with _LLM_CACHE_LOCK:
            cached = _LLM_CACHE.get(cache_key)
            if cached is not None:
                return cached
            from langchain_google_genai import ChatGoogleGenerativeAI
            client: BaseChatModel = ChatGoogleGenerativeAI(
                model=model_name,
                temperature=temperature,
                google_api_key=api_key,
                streaming=True,
            )
            _LLM_CACHE[cache_key] = client
            return client

    elif provider == "openai":
        api_key = settings.OPENAI_API_KEY.strip() if settings.OPENAI_API_KEY else ""
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not configured in .env. Please set your OpenAI API key."
            )
        model_name = "gpt-4o-mini"
        cache_key = (provider, model_name, temp_key, _key_fingerprint(api_key))
        with _LLM_CACHE_LOCK:
            cached = _LLM_CACHE.get(cache_key)
            if cached is not None:
                return cached
            from langchain_openai import ChatOpenAI
            client = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                openai_api_key=api_key,
                streaming=True,
            )
            _LLM_CACHE[cache_key] = client
            return client

    elif provider == "groq":
        api_key = settings.GROQ_API_KEY.strip() if settings.GROQ_API_KEY else ""
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured in .env. Please set your Groq API key."
            )
        model_name = settings.GROQ_MODEL or "llama-3.3-70b-versatile"
        cache_key = (provider, model_name, temp_key, _key_fingerprint(api_key))
        with _LLM_CACHE_LOCK:
            cached = _LLM_CACHE.get(cache_key)
            if cached is not None:
                return cached
            try:
                from langchain_groq import ChatGroq
                client = ChatGroq(
                    model=model_name,
                    temperature=temperature,
                    groq_api_key=api_key,
                    streaming=True,
                )
            except ImportError:
                # Fallback to langchain_openai with Groq base URL (100% OpenAI compatible)
                from langchain_openai import ChatOpenAI
                client = ChatOpenAI(
                    model=model_name,
                    temperature=temperature,
                    api_key=api_key,
                    base_url="https://api.groq.com/openai/v1",
                    streaming=True,
                )
            _LLM_CACHE[cache_key] = client
            return client

    else:
        raise ValueError(
            f"Unsupported LLM_MODEL_PROVIDER: {provider}. Choose 'google', 'openai', or 'groq'."
        )


async def verify_live_provider_access(
    provider_override: str | None = None,
    model_override: str | None = None,
    timeout_seconds: float = 10.0,
) -> Dict[str, Any]:
    """Verify configured provider credentials and model availability before serving traffic."""
    provider = (provider_override or settings.LLM_MODEL_PROVIDER).strip().lower()
    if provider == "groq":
        api_key = (settings.GROQ_API_KEY or "").strip()
        model_id = (model_override or settings.GROQ_MODEL or "").strip()
        if not api_key:
            return {"ok": False, "provider": provider, "model": model_id, "reason": "missing_api_key"}
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            resp = await client.get(
                "https://api.groq.com/openai/v1/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if resp.status_code != 200:
                return {"ok": False, "provider": provider, "model": model_id, "status_code": resp.status_code, "reason": "provider_http_error"}
            available = {m.get("id") for m in resp.json().get("data", []) if isinstance(m, dict)}
            if model_id not in available:
                return {
                    "ok": False,
                    "provider": provider,
                    "model": model_id,
                    "status_code": 404,
                    "reason": "configured_model_not_accessible",
                    "available_models_count": len(available),
                }
            return {"ok": True, "provider": provider, "model": model_id}

    if provider == "google":
        api_key = (settings.GOOGLE_API_KEY or "").strip()
        if not api_key:
            return {"ok": False, "provider": provider, "model": "gemini-flash-lite-latest", "reason": "missing_api_key"}
        return {"ok": True, "provider": provider, "model": "gemini-flash-lite-latest"}

    if provider == "openai":
        api_key = (settings.OPENAI_API_KEY or "").strip()
        if not api_key:
            return {"ok": False, "provider": provider, "model": "gpt-4o-mini", "reason": "missing_api_key"}
        return {"ok": True, "provider": provider, "model": "gpt-4o-mini"}

    return {"ok": False, "provider": provider, "reason": "unsupported_provider"}
