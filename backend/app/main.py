from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from slowapi.errors import RateLimitExceeded

from app.api.router import api_router
from app.core.config import (
    Settings,
    settings,
    validate_provider_credentials_and_models,
    validate_runtime_settings,
)
from app.core.rate_limit import limiter, rate_limit_exceeded_handler

# Setup standard logging
logging.basicConfig(
    level=logging.INFO if not settings.DEBUG else logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class SecurityHeadersMiddleware:
    """Pure ASGI middleware to add security headers without buffering SSE streams."""

    def __init__(self, app: ASGIApp, *, enable_hsts: bool = False) -> None:
        self.app = app
        self.enable_hsts = enable_hsts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_security_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
                headers.setdefault(
                    "Permissions-Policy",
                    "camera=(), microphone=(), geolocation=()",
                )
                if self.enable_hsts:
                    headers.setdefault(
                        "Strict-Transport-Security",
                        "max-age=31536000; includeSubDomains",
                    )
            await send(message)

        await self.app(scope, receive, send_with_security_headers)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan context manager for startup and shutdown routines."""
    logger.info("Initializing application resources...")

    app_settings = getattr(app.state, "settings", settings)
    validate_runtime_settings(app_settings)
    for provider_issue in validate_provider_credentials_and_models(app_settings):
        logger.warning("Provider startup configuration notice: %s", provider_issue)

    # Ensure upload directory exists
    upload_path = Path(app_settings.UPLOAD_DIR)
    upload_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"{app_settings.PROJECT_NAME} startup complete.")

    yield

    logger.info("Shutting down application resources...")


def create_application(app_settings: Settings = settings) -> FastAPI:
    """Application factory for FastAPI instance."""
    validate_runtime_settings(app_settings)

    app = FastAPI(
        title=app_settings.PROJECT_NAME,
        version="0.1.0",
        openapi_url=f"{app_settings.API_V1_STR}/openapi.json",
        docs_url=f"{app_settings.API_V1_STR}/docs",
        redoc_url=f"{app_settings.API_V1_STR}/redoc",
        lifespan=lifespan,
    )
    app.state.settings = app_settings

    # Rate Limiter setup
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

    # Global unhandled exception handler to guarantee generic JSON 500 response and CORS headers
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception(
            "Unhandled server error processing %s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error."},
        )

    # Cross-Origin Resource Sharing (CORS) setup: explicit trusted origins only, no wildcard/regex
    allowed_origins = [
        origin.rstrip("/")
        for origin in app_settings.BACKEND_CORS_ORIGINS
        if origin and origin != "*"
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Accept",
            "Origin",
            "X-Requested-With",
            "Cache-Control",
        ],
    )
    app.add_middleware(SecurityHeadersMiddleware, enable_hsts=app_settings.is_production)

    # API routers
    app.include_router(api_router, prefix=app_settings.API_V1_STR)

    @app.get("/", tags=["Root"], status_code=status.HTTP_200_OK)
    async def root():
        return JSONResponse(
            content={
                "message": f"Welcome to {app_settings.PROJECT_NAME}",
                "docs": f"{app_settings.API_V1_STR}/docs",
                "health": f"{app_settings.API_V1_STR}/health",
            }
        )

    return app


app = create_application()
