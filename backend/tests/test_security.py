from datetime import datetime, timedelta, timezone
import io
import ssl
import types
import uuid

import pytest
from httpx import ASGITransport, AsyncClient
from pypdf import PdfWriter
from starlette.requests import Request

from app.api.v1.deps import get_current_user, get_db
from app.api.v1.endpoints import documents as documents_endpoints
from app.api.v1.endpoints import rag as rag_endpoints
from app.core.config import (
    DEFAULT_DEV_CORS_ORIGINS,
    DEV_ONLY_FALLBACK_SECRET,
    Settings,
    validate_runtime_settings,
)
from app.core.rate_limit import get_client_identifier, limiter
from app.core.security import (
    create_access_token,
    decode_access_token,
    get_password_hash,
    verify_password,
)
from app.main import create_application
from app.models.document import DocumentStatus
from app.models.user import User
from app.schemas.document import DocumentResponse
from app.worker.celery_app import build_redis_ssl_config


VALID_PROD_SECRET = "9f4c2b8a1d7e603f5c8b2a9d4e1f7c3a6b8d2e5f9a1c4b7e0d3f6a9c2b5e8d1a"


def _valid_prod_kwargs(**overrides):
    base = {
        "_env_file": None,
        "ENVIRONMENT": "production",
        "DEBUG": False,
        "SECRET_KEY": VALID_PROD_SECRET,
        "BACKEND_CORS_ORIGINS": ["https://app.example.com"],
    }
    base.update(overrides)
    return base


class TestProductionConfigValidation:
    @pytest.mark.parametrize(
        "default_secret",
        [
            DEV_ONLY_FALLBACK_SECRET,
            "dev-only-local-jwt-secret-replace-for-production",
            "change-me-super-secret-key-production-ready",
            "generate-a-strong-random-hex-string-for-production",
            "changeme",
            "your-secret-key-here",
        ],
    )
    def test_production_rejects_default_jwt_secrets(self, default_secret: str):
        with pytest.raises(ValueError) as exc_info:
            Settings(**_valid_prod_kwargs(SECRET_KEY=default_secret))
        assert default_secret not in str(exc_info.value)

    @pytest.mark.parametrize(
        "bad_secret",
        [
            "",
            "   ",
            "too-short-secret-123",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ],
    )
    def test_production_rejects_missing_or_invalid_secrets(self, bad_secret: str):
        with pytest.raises(ValueError) as exc_info:
            Settings(**_valid_prod_kwargs(SECRET_KEY=bad_secret))
        if bad_secret.strip():
            assert bad_secret not in str(exc_info.value)

    @pytest.mark.parametrize("env_name", ["production", "PRODUCTION", "prod"])
    def test_production_rejects_debug_true(self, env_name: str):
        with pytest.raises(ValueError, match="DEBUG"):
            Settings(**_valid_prod_kwargs(ENVIRONMENT=env_name, DEBUG=True))

    @pytest.mark.parametrize(
        "bad_cors",
        [
            ["*"],
            "*",
            ["https://*"],
            ["https://app.example.com", "*"],
            [],
            "",
        ],
    )
    def test_production_rejects_wildcard_or_empty_cors(self, bad_cors):
        with pytest.raises(ValueError):
            Settings(**_valid_prod_kwargs(BACKEND_CORS_ORIGINS=bad_cors))

    def test_valid_production_configuration_accepted(self):
        cfg = Settings(**_valid_prod_kwargs(BACKEND_CORS_ORIGINS="https://app.example.com/,https://admin.example.com"))
        assert cfg.is_production is True
        assert cfg.DEBUG is False
        assert cfg.BACKEND_CORS_ORIGINS == [
            "https://app.example.com",
            "https://admin.example.com",
        ]

        prod_app = create_application(cfg)
        assert prod_app.title == cfg.PROJECT_NAME

    def test_startup_validation_rejects_mutated_unsafe_settings(self):
        cfg = Settings(**_valid_prod_kwargs())
        cfg.DEBUG = True
        with pytest.raises(ValueError, match="DEBUG"):
            create_application(cfg)

        cfg2 = Settings(**_valid_prod_kwargs())
        cfg2.SECRET_KEY = "change-me-super-secret-key-production-ready"
        with pytest.raises(ValueError, match="SECRET_KEY"):
            validate_runtime_settings(cfg2)

    def test_development_defaults_convenient_and_support_localhost(self, monkeypatch):
        monkeypatch.delenv("SECRET_KEY", raising=False)
        monkeypatch.delenv("BACKEND_CORS_ORIGINS", raising=False)
        dev_cfg = Settings(_env_file=None, ENVIRONMENT="development", DEBUG=True)
        assert dev_cfg.is_production is False
        assert dev_cfg.SECRET_KEY == DEV_ONLY_FALLBACK_SECRET
        for origin in DEFAULT_DEV_CORS_ORIGINS:
            assert origin in dev_cfg.BACKEND_CORS_ORIGINS

    def test_development_secret_consistent_across_multiple_instances(self, monkeypatch):
        monkeypatch.delenv("SECRET_KEY", raising=False)
        cfg_a = Settings(_env_file=None, ENVIRONMENT="development", DEBUG=True)
        cfg_b = Settings(_env_file=None, ENVIRONMENT="development", DEBUG=True)
        assert cfg_a.SECRET_KEY == cfg_b.SECRET_KEY

        token = create_access_token(
            subject="dev-user-1",
            secret_key=cfg_a.SECRET_KEY,
            algorithm=cfg_a.ALGORITHM,
        )
        decoded = decode_access_token(
            token,
            secret_key=cfg_b.SECRET_KEY,
            algorithm=cfg_b.ALGORITHM,
        )
        assert decoded is not None
        assert decoded["sub"] == "dev-user-1"

        env_cfg_a = Settings(
            _env_file=None,
            ENVIRONMENT="development",
            SECRET_KEY="stable-local-dev-secret-value",
        )
        env_cfg_b = Settings(
            _env_file=None,
            ENVIRONMENT="development",
            SECRET_KEY="stable-local-dev-secret-value",
        )
        assert env_cfg_a.SECRET_KEY == env_cfg_b.SECRET_KEY == "stable-local-dev-secret-value"


class TestCORSSecurity:
    @pytest.mark.asyncio
    async def test_untrusted_cors_origin_rejected_and_trusted_allowed(self):
        cfg = Settings(**_valid_prod_kwargs(BACKEND_CORS_ORIGINS=["https://app.example.com"]))
        prod_app = create_application(cfg)

        transport = ASGITransport(app=prod_app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            # Untrusted origin preflight
            evil_preflight = await ac.options(
                "/api/v1/health",
                headers={
                    "Origin": "https://evil.example.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert evil_preflight.headers.get("access-control-allow-origin") is None

            # Untrusted origin actual request
            evil_get = await ac.get(
                "/api/v1/health",
                headers={"Origin": "https://evil.example.com"},
            )
            assert evil_get.status_code == 200
            assert evil_get.headers.get("access-control-allow-origin") is None

            # Trusted origin preflight and actual request
            good_preflight = await ac.options(
                "/api/v1/health",
                headers={
                    "Origin": "https://app.example.com",
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "Authorization,Content-Type",
                },
            )
            assert good_preflight.status_code == 200
            assert good_preflight.headers.get("access-control-allow-origin") == "https://app.example.com"
            assert good_preflight.headers.get("access-control-allow-credentials") == "true"

            good_get = await ac.get(
                "/api/v1/health",
                headers={"Origin": "https://app.example.com"},
            )
            assert good_get.status_code == 200
            assert good_get.headers.get("access-control-allow-origin") == "https://app.example.com"


class TestExceptionHandlingAndLogging:
    @pytest.mark.asyncio
    async def test_unhandled_exception_does_not_leak_internal_details(self):
        cfg = Settings(**_valid_prod_kwargs())
        prod_app = create_application(cfg)

        @prod_app.get("/api/v1/_test-boom")
        async def _boom():
            raise RuntimeError("SECRET_DB_CONN=postgres://admin:topsecret@db/prod /app/uploads/secret.pdf")

        transport = ASGITransport(app=prod_app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            resp = await ac.get("/api/v1/_test-boom")

        assert resp.status_code == 500
        body = resp.json()
        assert body == {"detail": "Internal server error."}
        assert "topsecret" not in resp.text
        assert "SECRET_DB_CONN" not in resp.text
        assert "/app/uploads" not in resp.text

    def test_rate_limit_identifier_does_not_expose_raw_token(self):
        raw_token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NSJ9.signature"
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/api/v1/documents",
            "headers": [(b"authorization", f"Bearer {raw_token}".encode("latin-1"))],
            "client": ("127.0.0.1", 12345),
        }
        request = Request(scope)
        ident = get_client_identifier(request)
        assert ident.startswith("user:")
        assert raw_token[:16] not in ident


class TestFilePathExposure:
    def test_document_response_schema_excludes_file_path(self):
        assert "file_path" not in DocumentResponse.model_fields

        fake_doc = types.SimpleNamespace(
            id=uuid.uuid4(),
            user_id=uuid.uuid4(),
            filename="report.pdf",
            file_path="/app/uploads/tenant-1/report.pdf",
            status=DocumentStatus.COMPLETED,
            error_message=None,
            created_at=datetime.now(timezone.utc),
        )
        serialized = DocumentResponse.model_validate(fake_doc).model_dump()
        assert "file_path" not in serialized
        assert serialized["filename"] == "report.pdf"
        assert serialized["status"] == DocumentStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_documents_endpoint_omits_file_path(self):
        cfg = Settings(**_valid_prod_kwargs())
        test_app = create_application(cfg)

        user_id = uuid.uuid4()
        doc_id = uuid.uuid4()
        now = datetime.now(timezone.utc)
        fake_user = User(id=user_id, email="tenant@example.com", hashed_password="x", is_active=True)
        fake_doc = types.SimpleNamespace(
            id=doc_id,
            user_id=user_id,
            filename="policy.pdf",
            file_path="/var/lib/rag/uploads/secret_internal_path/policy.pdf",
            status=DocumentStatus.COMPLETED,
            error_message=None,
            created_at=now,
        )

        class _FakeResult:
            def scalars(self):
                return self

            def all(self):
                return [fake_doc]

            def scalar_one_or_none(self):
                return fake_doc

        class _FakeDB:
            async def execute(self, stmt):
                return _FakeResult()

        async def _override_db():
            yield _FakeDB()

        from app.api.v1.deps import get_current_user

        test_app.dependency_overrides[get_db] = _override_db
        test_app.dependency_overrides[get_current_user] = lambda: fake_user

        try:
            transport = ASGITransport(app=test_app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                list_resp = await ac.get("/api/v1/documents")
                assert list_resp.status_code == 200
                items = list_resp.json()
                assert len(items) == 1
                assert "file_path" not in items[0]
                assert "/var/lib/rag" not in list_resp.text
                assert items[0]["filename"] == "policy.pdf"

                detail_resp = await ac.get(f"/api/v1/documents/{doc_id}")
                assert detail_resp.status_code == 200
                detail = detail_resp.json()
                assert "file_path" not in detail
                assert "/var/lib/rag" not in detail_resp.text
        finally:
            test_app.dependency_overrides.clear()


class TestAuthFunctionalityPreserved:
    def test_password_hashing_and_jwt_roundtrip(self):
        hashed = get_password_hash("StrongPassword123!")
        assert verify_password("StrongPassword123!", hashed) is True
        assert verify_password("WrongPassword", hashed) is False

        user_id = str(uuid.uuid4())
        token = create_access_token(subject=user_id)
        payload = decode_access_token(token)
        assert payload is not None
        assert payload["sub"] == user_id

    @pytest.mark.asyncio
    async def test_register_login_and_me_flow(self, monkeypatch):
        cfg = Settings(**_valid_prod_kwargs())
        test_app = create_application(cfg)

        users_by_email: dict[str, User] = {}
        users_by_id: dict[uuid.UUID, User] = {}

        class _FakeResult:
            def __init__(self, obj):
                self._obj = obj

            def scalar_one_or_none(self):
                return self._obj

        class _InMemoryDB:
            def __init__(self):
                self._pending = []

            def add(self, obj):
                self._pending.append(obj)

            async def commit(self):
                for obj in self._pending:
                    if getattr(obj, "id", None) is None:
                        obj.id = uuid.uuid4()
                    if getattr(obj, "created_at", None) is None:
                        obj.created_at = datetime.now(timezone.utc)
                    users_by_email[obj.email] = obj
                    users_by_id[obj.id] = obj
                self._pending.clear()

            async def refresh(self, obj):
                return None

            async def execute(self, stmt):
                # Inspect bound literal parameter from simple WHERE User.email == ... or User.id == ...
                params = stmt.compile().params
                for val in params.values():
                    if isinstance(val, str) and val in users_by_email:
                        return _FakeResult(users_by_email[val])
                    if isinstance(val, uuid.UUID) and val in users_by_id:
                        return _FakeResult(users_by_id[val])
                return _FakeResult(None)

        db_instance = _InMemoryDB()

        async def _override_db():
            yield db_instance

        test_app.dependency_overrides[get_db] = _override_db
        # Disable Redis dependency in unit test rate limiter check
        monkeypatch.setattr(limiter, "enabled", False)

        try:
            transport = ASGITransport(app=test_app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                # 1. Register
                reg_resp = await ac.post(
                    "/api/v1/auth/register",
                    json={"email": "alice@example.com", "password": "SecurePass123!"},
                )
                assert reg_resp.status_code == 201
                reg_data = reg_resp.json()
                assert reg_data["email"] == "alice@example.com"
                assert "hashed_password" not in reg_data

                # 2. Duplicate register rejected cleanly with 400
                dup_resp = await ac.post(
                    "/api/v1/auth/register",
                    json={"email": "alice@example.com", "password": "SecurePass123!"},
                )
                assert dup_resp.status_code == 400

                # 3. JSON login
                login_json_resp = await ac.post(
                    "/api/v1/auth/login/json",
                    json={"email": "alice@example.com", "password": "SecurePass123!"},
                )
                assert login_json_resp.status_code == 200
                token = login_json_resp.json()["access_token"]
                assert token

                # 4. OAuth2 form login
                login_form_resp = await ac.post(
                    "/api/v1/auth/login",
                    data={"username": "alice@example.com", "password": "SecurePass123!"},
                )
                assert login_form_resp.status_code == 200
                assert login_form_resp.json()["access_token"]

                # 5. Wrong password returns 401
                bad_login_resp = await ac.post(
                    "/api/v1/auth/login/json",
                    json={"email": "alice@example.com", "password": "WrongPassword!"},
                )
                assert bad_login_resp.status_code == 401

                # 6. /auth/me succeeds with valid token
                me_resp = await ac.get(
                    "/api/v1/auth/me",
                    headers={"Authorization": f"Bearer {token}"},
                )
                assert me_resp.status_code == 200
                assert me_resp.json()["email"] == "alice@example.com"

                # 7. /auth/me rejects invalid token
                bad_me_resp = await ac.get(
                    "/api/v1/auth/me",
                    headers={"Authorization": "Bearer invalid.jwt.token"},
                )
                assert bad_me_resp.status_code == 401
        finally:
            test_app.dependency_overrides.clear()

    @pytest.mark.asyncio
    async def test_multi_instance_production_jwt_consistency_and_expired_rejection(self, monkeypatch):
        from app.core import security as security_module

        cfg_worker_1 = Settings(**_valid_prod_kwargs())
        cfg_worker_2 = Settings(**_valid_prod_kwargs())
        assert cfg_worker_1.SECRET_KEY == cfg_worker_2.SECRET_KEY

        app_worker_1 = create_application(cfg_worker_1)
        app_worker_2 = create_application(cfg_worker_2)

        user_id = uuid.uuid4()
        hashed = get_password_hash("ProdSecretPass123!")
        user_obj = User(
            id=user_id,
            email="multiworker@example.com",
            hashed_password=hashed,
            is_active=True,
            created_at=datetime.now(timezone.utc),
        )

        class _FakeResult:
            def __init__(self, obj):
                self._obj = obj

            def scalar_one_or_none(self):
                return self._obj

        class _FakeDB:
            async def execute(self, stmt):
                params = stmt.compile().params
                for val in params.values():
                    if val in (user_obj.email, user_obj.id):
                        return _FakeResult(user_obj)
                return _FakeResult(None)

        async def _override_db():
            yield _FakeDB()

        app_worker_1.dependency_overrides[get_db] = _override_db
        app_worker_2.dependency_overrides[get_db] = _override_db
        monkeypatch.setattr(limiter, "enabled", False)

        try:
            # Worker 1 signs token
            monkeypatch.setattr(security_module, "settings", cfg_worker_1)
            async with AsyncClient(transport=ASGITransport(app=app_worker_1), base_url="http://test") as ac1:
                login_resp = await ac1.post(
                    "/api/v1/auth/login/json",
                    json={"email": "multiworker@example.com", "password": "ProdSecretPass123!"},
                )
                assert login_resp.status_code == 200
                token = login_resp.json()["access_token"]

            # Worker 2 verifies token with its independent Settings instance
            monkeypatch.setattr(security_module, "settings", cfg_worker_2)
            async with AsyncClient(transport=ASGITransport(app=app_worker_2), base_url="http://test") as ac2:
                me_resp = await ac2.get(
                    "/api/v1/auth/me",
                    headers={"Authorization": f"Bearer {token}"},
                )
                assert me_resp.status_code == 200
                assert me_resp.json()["email"] == "multiworker@example.com"

                # Expired token must be rejected
                expired_token = create_access_token(
                    subject=user_id,
                    expires_delta=timedelta(seconds=-10),
                    secret_key=cfg_worker_1.SECRET_KEY,
                    algorithm=cfg_worker_1.ALGORITHM,
                )
                assert decode_access_token(
                    expired_token,
                    secret_key=cfg_worker_2.SECRET_KEY,
                    algorithm=cfg_worker_2.ALGORITHM,
                ) is None
                expired_resp = await ac2.get(
                    "/api/v1/auth/me",
                    headers={"Authorization": f"Bearer {expired_token}"},
                )
                assert expired_resp.status_code == 401

                # Wrong-secret token must be rejected
                wrong_secret_token = create_access_token(
                    subject=user_id,
                    secret_key="different-signing-key-that-must-fail-verification-123",
                )
                wrong_resp = await ac2.get(
                    "/api/v1/auth/me",
                    headers={"Authorization": f"Bearer {wrong_secret_token}"},
                )
                assert wrong_resp.status_code == 401
        finally:
            app_worker_1.dependency_overrides.clear()
            app_worker_2.dependency_overrides.clear()


def _make_valid_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestPDFUploadValidation:
    @pytest.mark.asyncio
    async def test_upload_rejects_spoofed_malformed_and_oversized_pdfs(self, tmp_path, monkeypatch):
        cfg = Settings(**_valid_prod_kwargs(UPLOAD_DIR=str(tmp_path)))
        test_app = create_application(cfg)

        user_id = uuid.uuid4()
        fake_user = User(id=user_id, email="uploader@example.com", hashed_password="x", is_active=True)
        valid_pdf = _make_valid_pdf_bytes()

        class _FakeDB:
            def add(self, obj):
                return None

            async def commit(self):
                return None

            async def refresh(self, obj):
                return None

        async def _override_db():
            yield _FakeDB()

        test_app.dependency_overrides[get_db] = _override_db
        test_app.dependency_overrides[get_current_user] = lambda: fake_user
        monkeypatch.setattr(limiter, "enabled", False)
        monkeypatch.setattr(documents_endpoints.settings, "UPLOAD_DIR", str(tmp_path))
        monkeypatch.setattr(
            documents_endpoints.process_document_task,
            "delay",
            lambda doc_id, uid: types.SimpleNamespace(id="celery-job-123"),
        )

        try:
            async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as ac:
                # 1. Spoofed .pdf with non-PDF bytes
                spoofed = await ac.post(
                    "/api/v1/documents/upload",
                    files={"file": ("evil.pdf", b"<html><script>alert(1)</script></html>", "application/pdf")},
                )
                assert spoofed.status_code == 400
                assert "signature" in spoofed.json()["detail"].lower()

                # 2. Malformed PDF with %PDF- prefix but corrupt structure
                malformed = await ac.post(
                    "/api/v1/documents/upload",
                    files={"file": ("corrupt.pdf", b"%PDF-1.4\nnot-a-real-pdf-body", "application/pdf")},
                )
                assert malformed.status_code == 400
                assert "malformed" in malformed.json()["detail"].lower()

                # 3. Valid PDF bytes with mismatched extension
                wrong_ext = await ac.post(
                    "/api/v1/documents/upload",
                    files={"file": ("payload.txt", valid_pdf, "text/plain")},
                )
                assert wrong_ext.status_code == 400

                # 4. Mismatched Content-Type with .pdf extension
                wrong_ct = await ac.post(
                    "/api/v1/documents/upload",
                    files={"file": ("doc.pdf", valid_pdf, "text/html")},
                )
                assert wrong_ct.status_code == 400

                # 5. Valid PDF succeeds
                ok_resp = await ac.post(
                    "/api/v1/documents/upload",
                    files={"file": ("valid.pdf", valid_pdf, "application/pdf")},
                )
                assert ok_resp.status_code == 202
                assert ok_resp.json()["filename"] == "valid.pdf"

                # 6. Upload size limit preserved (temporarily lower limit for fast test)
                monkeypatch.setattr(documents_endpoints, "MAX_FILE_SIZE_BYTES", 100)
                oversized = await ac.post(
                    "/api/v1/documents/upload",
                    files={"file": ("big.pdf", valid_pdf, "application/pdf")},
                )
                assert oversized.status_code == 413
        finally:
            test_app.dependency_overrides.clear()


class TestSecurityHeadersAndSSE:
    @pytest.mark.asyncio
    async def test_security_headers_and_sse_streaming_compatibility(self, monkeypatch):
        cfg = Settings(**_valid_prod_kwargs())
        prod_app = create_application(cfg)

        user_id = uuid.uuid4()
        fake_user = User(id=user_id, email="sse@example.com", hashed_password="x", is_active=True)
        prod_app.dependency_overrides[get_current_user] = lambda: fake_user
        prod_app.dependency_overrides[get_db] = lambda: None
        monkeypatch.setattr(limiter, "enabled", False)

        async def _fake_stream(db, user_id, request):
            yield 'event: sources\ndata: {"citations": []}\n\n'
            yield 'event: token\ndata: {"token": "Hello"}\n\n'
            yield 'event: end\ndata: {"status": "completed"}\n\n'

        monkeypatch.setattr(rag_endpoints.rag_service, "stream_rag_response", _fake_stream)

        try:
            async with AsyncClient(transport=ASGITransport(app=prod_app), base_url="http://test") as ac:
                health_resp = await ac.get("/api/v1/health")
                assert health_resp.status_code == 200
                assert health_resp.headers.get("x-content-type-options") == "nosniff"
                assert health_resp.headers.get("x-frame-options") == "DENY"
                assert health_resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
                assert "strict-transport-security" in health_resp.headers
                assert "cross-origin-resource-policy" not in health_resp.headers

                sse_resp = await ac.post(
                    "/api/v1/query",
                    json={"query": "hello", "top_k": 3, "stream": True},
                )
                assert sse_resp.status_code == 200
                assert sse_resp.headers.get("x-content-type-options") == "nosniff"
                assert "text/event-stream" in sse_resp.headers.get("content-type", "")
                assert sse_resp.headers.get("cache-control") == "no-cache"
                assert "event: sources" in sse_resp.text
                assert "event: token" in sse_resp.text
                assert "event: end" in sse_resp.text
        finally:
            prod_app.dependency_overrides.clear()


class TestRedisSecurityConfig:
    def test_redis_password_consistency_and_tls_enforcement(self, monkeypatch):
        for var in ("REDIS_URL", "REDIS_TLS_URL", "CELERY_BROKER_URL", "CELERY_RESULT_BACKEND", "REDIS_PASSWORD"):
            monkeypatch.delenv(var, raising=False)
        cfg = Settings(
            **_valid_prod_kwargs(
                REDIS_URL="rediss://redis.internal:6380/0",
                REDIS_PASSWORD="strong-redis-password-123",
            )
        )
        expected_url = "rediss://:strong-redis-password-123@redis.internal:6380/0"
        assert cfg.REDIS_URL == expected_url
        assert cfg.CELERY_BROKER_URL == expected_url
        assert cfg.CELERY_RESULT_BACKEND == expected_url

    @pytest.mark.parametrize(
        "insecure_redis_url",
        [
            "rediss://:pw@redis.internal:6380/0?ssl_cert_reqs=CERT_NONE",
            "rediss://:pw@redis.internal:6380/0?ssl_cert_reqs=none",
        ],
    )
    def test_redis_rejects_disabled_tls_cert_verification(self, insecure_redis_url: str):
        with pytest.raises(ValueError, match="TLS certificate verification"):
            Settings(**_valid_prod_kwargs(CELERY_BROKER_URL=insecure_redis_url))

    def test_celery_ssl_config_requires_cert_verification(self):
        tls_cfg = build_redis_ssl_config("rediss://:pw@redis.internal:6380/0")
        assert tls_cfg == {"ssl_cert_reqs": ssl.CERT_REQUIRED}
        assert build_redis_ssl_config("redis://localhost:6379/0") is None
