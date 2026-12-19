from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator
from typing import List, Union, Any
import json
import logging
import os
from urllib.parse import parse_qs, quote, urlparse, urlunparse

logger = logging.getLogger(__name__)

DEV_ONLY_FALLBACK_SECRET = "dev-only-insecure-local-secret-do-not-use-in-production"

DEFAULT_DEV_CORS_ORIGINS: List[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]

INSECURE_SECRET_VALUES = {
    DEV_ONLY_FALLBACK_SECRET,
    "dev-only-local-jwt-secret-replace-for-production",
    "change-me-super-secret-key-production-ready",
    "generate-a-strong-random-hex-string-for-production",
    "secret",
    "changeme",
    "change-me",
    "your-secret-key",
    "your-secret-key-here",
    "supersecret",
    "dev-secret",
    "development-secret",
    "test-secret",
    "default-secret",
    "password",
    "123456",
}

MIN_PRODUCTION_SECRET_LENGTH = 32
MIN_PRODUCTION_SECRET_UNIQUE_CHARS = 8


def _is_insecure_secret(secret: str) -> bool:
    """Return True if a secret matches a known placeholder or weak pattern."""
    normalized = secret.strip().lower()
    if not normalized:
        return True
    if normalized in INSECURE_SECRET_VALUES:
        return True
    placeholder_markers = (
        "change-me",
        "changeme",
        "generate-a-strong",
        "your-secret",
        "dev-only",
        "do-not-use-in-production",
    )
    return any(marker in normalized for marker in placeholder_markers)


def _apply_redis_password(url: str, password: str) -> str:
    """Inject REDIS_PASSWORD into a redis/rediss URL if credentials are not already present."""
    if not url or not password:
        return url
    parsed = urlparse(url)
    if parsed.scheme not in ("redis", "rediss") or parsed.password is not None:
        return url
    host = parsed.hostname or "localhost"
    port = f":{parsed.port}" if parsed.port else ""
    user = quote(parsed.username, safe="") if parsed.username else ""
    encoded_pw = quote(password, safe="")
    netloc = f"{user}:{encoded_pw}@{host}{port}"
    return urlunparse(parsed._replace(netloc=netloc))


def _has_disabled_tls_verify(url: str) -> bool:
    """Return True if a URL explicitly disables TLS certificate verification."""
    if not url:
        return False
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    for val in params.get("ssl_cert_reqs", []):
        if val.strip().lower() in {"none", "cert_none", "0", "false"}:
            return True
    return False


def _validate_origin(origin: str) -> str:
    """Validate and normalize a single CORS origin."""
    cleaned = origin.strip().rstrip("/")
    if not cleaned:
        raise ValueError("CORS origin entries must not be empty.")
    if "*" in cleaned:
        raise ValueError(
            "Wildcard CORS origins ('*') are not allowed when credentials are enabled."
        )
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid CORS origin '{cleaned}'. Origins must include scheme and host (e.g. 'https://app.example.com')."
        )
    if parsed.path not in ("", "/") or parsed.params or parsed.query or parsed.fragment:
        raise ValueError(
            f"Invalid CORS origin '{cleaned}'. Origins must not contain paths, queries, or fragments."
        )
    return f"{parsed.scheme}://{parsed.netloc}"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Environment
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    # Application
    PROJECT_NAME: str = "Multi-Tenant RAG API"
    API_V1_STR: str = "/api/v1"
    BACKEND_CORS_ORIGINS: Union[List[str], str] = Field(
        default_factory=list,
        description="Explicit list of trusted CORS origins",
    )

    @field_validator("BACKEND_CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Any) -> List[str]:
        if v is None:
            return []
        if isinstance(v, str):
            v = v.strip()
            if not v:
                return []
            if v.startswith("[") and v.endswith("]"):
                try:
                    parsed = json.loads(v)
                    if isinstance(parsed, list):
                        return [str(i).strip() for i in parsed if str(i).strip()]
                except Exception:
                    pass
            return [i.strip() for i in v.split(",") if i.strip()]
        if isinstance(v, (list, tuple)):
            return [str(i).strip() for i in v if str(i).strip()]
        raise ValueError("BACKEND_CORS_ORIGINS must be a list of origins or comma-separated string.")

    # Security & Auth
    SECRET_KEY: str = Field(
        default="",
        description="JWT secret key (must be a securely generated random value in production)",
        repr=False,
    )
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # PostgreSQL Database
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db",
        description="Async SQLAlchemy database URL (PostgreSQL with pgvector)",
        repr=False,
    )

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def assemble_database_url(cls, v: Any) -> str:
        if isinstance(v, str):
            from urllib.parse import urlparse, parse_qs, urlencode, urlunparse
            parsed = urlparse(v)
            scheme = parsed.scheme
            if scheme in ("postgresql", "postgres", "postgresql+psycopg2"):
                scheme = "postgresql+asyncpg"

            params = parse_qs(parsed.query)
            new_params = {}

            # asyncpg expects 'ssl=require' instead of libpq's 'sslmode=require'
            if "ssl" in params or "sslmode" in params:
                ssl_val = params.get("ssl", params.get("sslmode", ["require"]))[0]
                if ssl_val not in ("disable", "false", "0"):
                    new_params["ssl"] = "require"

            # Whitelist valid asyncpg connection parameters and discard libpq-only parameters
            # (such as channel_binding, gssencmode, sslrootcert, etc.)
            asyncpg_valid_params = {"timeout", "command_timeout", "statement_cache_size", "server_settings"}
            for k, val in params.items():
                if k in asyncpg_valid_params:
                    new_params[k] = val[0]

            new_query = urlencode(new_params)
            return urlunparse(parsed._replace(scheme=scheme, query=new_query))
        return str(v)

    # Redis & Celery
    REDIS_URL: Union[str, None] = Field(default=None, repr=False)
    REDIS_PASSWORD: str = Field(default="", repr=False)
    CELERY_BROKER_URL: str = Field(default="redis://localhost:6379/0", repr=False)
    CELERY_RESULT_BACKEND: str = Field(default="redis://localhost:6379/0", repr=False)

    @field_validator("CELERY_BROKER_URL", mode="before")
    @classmethod
    def assemble_celery_broker(cls, v: Any) -> str:
        redis_env = os.environ.get("REDIS_URL") or os.environ.get("REDIS_TLS_URL")
        if redis_env:
            return redis_env
        return str(v) if v else "redis://localhost:6379/0"

    @field_validator("CELERY_RESULT_BACKEND", mode="before")
    @classmethod
    def assemble_celery_backend(cls, v: Any) -> str:
        redis_env = os.environ.get("REDIS_URL") or os.environ.get("REDIS_TLS_URL")
        if redis_env:
            return redis_env
        return str(v) if v else "redis://localhost:6379/0"

    # Storage
    UPLOAD_DIR: str = "./uploads"

    # AI / LLM Configuration
    GOOGLE_API_KEY: str = Field(default="", repr=False)
    OPENAI_API_KEY: str = Field(default="", repr=False)
    GROQ_API_KEY: str = Field(default="", repr=False)
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    HUGGINGFACE_API_KEY: str = Field(default="", repr=False)
    HUGGINGFACE_EMBEDDING_MODEL: str = "BAAI/bge-base-en-v1.5"
    EMBEDDING_MODEL_PROVIDER: str = "google"
    LLM_MODEL_PROVIDER: str = "google"
    EMBEDDING_DIMENSION: int = 768

    # Retrieval & Vector Search Configuration
    RRF_K: int = Field(default=60, ge=1)
    RRF_CANDIDATE_MULTIPLIER: int = Field(default=4, ge=1)
    RRF_MIN_CANDIDATES: int = Field(default=20, ge=1)
    HNSW_EF_SEARCH: int = Field(default=100, ge=1)
    HNSW_ITERATIVE_SCAN: str = "relaxed_order"
    VECTOR_EXACT_FALLBACK_THRESHOLD: int = Field(default=500, ge=0)
    FTS_RANK_NORMALIZATION: int = Field(default=32, ge=0)

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.strip().lower() in {"production", "prod"}

    def __init__(self, **values: Any) -> None:
        super().__init__(**values)
        self.ENVIRONMENT = self.ENVIRONMENT.strip().lower() or "development"
        validate_runtime_settings(self)


def validate_runtime_settings(cfg: Settings) -> None:
    """Validate security configuration during initialization and application startup.

    Never includes secret values in exception messages or logs.
    """
    is_prod = cfg.is_production

    # 1. DEBUG validation
    if is_prod and cfg.DEBUG:
        raise ValueError("Invalid production configuration: DEBUG must be False in production.")

    # 2. SECRET_KEY validation
    secret = (cfg.SECRET_KEY or "").strip()
    if is_prod:
        if not secret:
            raise ValueError(
                "Invalid production configuration: SECRET_KEY environment variable is required."
            )
        if _is_insecure_secret(secret):
            raise ValueError(
                "Invalid production configuration: SECRET_KEY must not use an insecure default or placeholder value."
            )
        if len(secret) < MIN_PRODUCTION_SECRET_LENGTH:
            raise ValueError(
                f"Invalid production configuration: SECRET_KEY must be at least {MIN_PRODUCTION_SECRET_LENGTH} characters long."
            )
        if len(set(secret)) < MIN_PRODUCTION_SECRET_UNIQUE_CHARS:
            raise ValueError(
                "Invalid production configuration: SECRET_KEY has insufficient character diversity."
            )
    else:
        if not secret:
            cfg.SECRET_KEY = DEV_ONLY_FALLBACK_SECRET
            logger.warning(
                "SECRET_KEY is not set in %s environment; using development-only fallback secret. "
                "Set SECRET_KEY in .env for custom local secrets (disallowed in production).",
                cfg.ENVIRONMENT,
            )
        elif _is_insecure_secret(secret):
            logger.warning(
                "SECRET_KEY uses a development-only secret in %s environment; replace before deploying to production.",
                cfg.ENVIRONMENT,
            )

    # 3. CORS validation
    raw_origins = cfg.BACKEND_CORS_ORIGINS if isinstance(cfg.BACKEND_CORS_ORIGINS, list) else []
    if not raw_origins:
        if is_prod:
            raise ValueError(
                "Invalid production configuration: BACKEND_CORS_ORIGINS must explicitly specify trusted origins."
            )
        cfg.BACKEND_CORS_ORIGINS = list(DEFAULT_DEV_CORS_ORIGINS)
    else:
        cfg.BACKEND_CORS_ORIGINS = [_validate_origin(origin) for origin in raw_origins]

    # 4. Redis & Celery connection consistency + TLS verification enforcement
    default_redis = "redis://localhost:6379/0"
    if cfg.REDIS_URL:
        if cfg.CELERY_BROKER_URL == default_redis:
            cfg.CELERY_BROKER_URL = cfg.REDIS_URL
        if cfg.CELERY_RESULT_BACKEND == default_redis:
            cfg.CELERY_RESULT_BACKEND = cfg.REDIS_URL

    redis_pw = (cfg.REDIS_PASSWORD or "").strip()
    if redis_pw:
        if cfg.REDIS_URL:
            cfg.REDIS_URL = _apply_redis_password(cfg.REDIS_URL, redis_pw)
        cfg.CELERY_BROKER_URL = _apply_redis_password(cfg.CELERY_BROKER_URL, redis_pw)
        cfg.CELERY_RESULT_BACKEND = _apply_redis_password(cfg.CELERY_RESULT_BACKEND, redis_pw)

    for redis_uri in (cfg.REDIS_URL, cfg.CELERY_BROKER_URL, cfg.CELERY_RESULT_BACKEND):
        if redis_uri and _has_disabled_tls_verify(redis_uri):
            raise ValueError(
                "Invalid Redis configuration: disabling TLS certificate verification is not allowed."
            )


settings = Settings()
