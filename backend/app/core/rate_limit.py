import hashlib
import logging
from urllib.parse import urlparse
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.core.config import settings

logger = logging.getLogger(__name__)


def _redact_uri(uri: str) -> str:
    """Return a log-safe URI without embedded credentials."""
    parsed = urlparse(uri)
    host = parsed.hostname or "localhost"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{host}{port}{parsed.path}"


def get_client_identifier(request: Request) -> str:
    """Extract a unique client identifier for rate limiting.

    If the request has an Authorization header, hashes the token so raw
    credentials are never stored or logged. Otherwise falls back to client IP.
    """
    auth = request.headers.get("Authorization")
    if auth and auth.startswith("Bearer "):
        token = auth.split("Bearer ", 1)[1].strip()
        if token:
            token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]
            return f"user:{token_hash}"

    return get_remote_address(request)


# Initialize Redis-backed limiter with graceful in-memory fallback
_storage_uri = settings.REDIS_URL or settings.CELERY_BROKER_URL or "redis://localhost:6379/0"

try:
    limiter = Limiter(
        key_func=get_client_identifier,
        storage_uri=_storage_uri,
        strategy="moving-window",
    )
    logger.info("Rate limiter initialized with Redis backend: %s", _redact_uri(_storage_uri))
except Exception:
    logger.warning("Failed to connect rate limiter to Redis; falling back to memory storage.")
    limiter = Limiter(
        key_func=get_client_identifier,
        strategy="moving-window",
    )


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> Response:
    """Generate consistent HTTP 429 JSON response when rate limit is exceeded."""
    client_id = get_client_identifier(request)
    logger.warning(
        f"Rate limit exceeded on '{request.method} {request.url.path}' by '{client_id}': {exc.detail}"
    )
    
    response = JSONResponse(
        status_code=429,
        content={
            "detail": f"Rate limit exceeded: {exc.detail}. Please wait before making more requests.",
            "error": "rate_limit_exceeded",
        },
    )
    response.headers["Retry-After"] = "60"
    return response
