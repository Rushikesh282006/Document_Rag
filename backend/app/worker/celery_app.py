import ssl
from typing import Optional
from celery import Celery
from app.core.config import settings


def build_redis_ssl_config(url: str) -> Optional[dict]:
    """Enable strict TLS certificate verification for rediss:// Redis URLs."""
    if url and url.startswith("rediss://"):
        return {"ssl_cert_reqs": ssl.CERT_REQUIRED}
    return None


celery_app = Celery(
    "rag_worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    imports=["app.worker.tasks"],
    broker_use_ssl=build_redis_ssl_config(settings.CELERY_BROKER_URL),
    redis_backend_use_ssl=build_redis_ssl_config(settings.CELERY_RESULT_BACKEND),
)

