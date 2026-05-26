"""
Stateless OAuth provider for horizontal scaling without shared storage.

Ports the HMAC-signed state pattern from mcp-gsc (Go) to Python.
All OAuth state is encoded in HMAC-signed tokens or base64url-wrapped
auth codes — no server-side storage needed.
"""

from __future__ import annotations

import base64
import hashlib
import hmac as hmac_mod
import json
import logging
import secrets
import time
from typing import Any
from urllib.parse import urlencode

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from auth.external_oauth_provider import ExternalOAuthProvider

logger = logging.getLogger(__name__)

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"


def encode_signed_state(
    hmac_key: bytes,
    client_state: str,
    client_redirect_uri: str,
    code_challenge: str,
    ttl_seconds: int = 600,
) -> str:
    payload = json.dumps(
        {
            "client_state": client_state,
            "client_redirect_uri": client_redirect_uri,
            "code_challenge": code_challenge,
            "exp": int(time.time()) + ttl_seconds,
        },
        separators=(",", ":"),
    ).encode()

    signature = hmac_mod.new(hmac_key, payload, hashlib.sha256).digest()
    combined = payload + signature
    return base64.urlsafe_b64encode(combined).rstrip(b"=").decode()


def decode_signed_state(hmac_key: bytes, encoded_state: str) -> dict[str, Any]:
    padding = 4 - len(encoded_state) % 4
    if padding != 4:
        encoded_state += "=" * padding
    combined = base64.urlsafe_b64decode(encoded_state)

    if len(combined) < 32:
        raise ValueError("state too short")

    payload_bytes = combined[:-32]
    provided_sig = combined[-32:]

    expected_sig = hmac_mod.new(hmac_key, payload_bytes, hashlib.sha256).digest()
    if not hmac_mod.compare_digest(provided_sig, expected_sig):
        raise ValueError("state signature verification failed")

    payload = json.loads(payload_bytes)

    if time.time() > payload["exp"]:
        raise ValueError("state expired")

    return payload


def wrap_auth_code(google_code: str, code_challenge: str) -> str:
    combined = f"{google_code}|{code_challenge}"
    return base64.urlsafe_b64encode(combined.encode()).rstrip(b"=").decode()


def unwrap_auth_code(wrapped_code: str) -> tuple[str, str]:
    padding = 4 - len(wrapped_code) % 4
    if padding != 4:
        wrapped_code += "=" * padding
    try:
        decoded = base64.urlsafe_b64decode(wrapped_code).decode()
    except Exception:
        raise ValueError("bad auth code encoding")

    parts = decoded.split("|", 1)
    if len(parts) != 2:
        raise ValueError("bad auth code format")
    return parts[0], parts[1]


def verify_pkce_s256(code_verifier: str, code_challenge: str) -> bool:
    digest = hashlib.sha256(code_verifier.encode()).digest()
    computed = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return hmac_mod.compare_digest(computed, code_challenge)


class StatelessOAuthProvider(ExternalOAuthProvider):
    """Stateless OAuth provider — no server-side storage needed.

    Extends ExternalOAuthProvider (which validates ya29.* tokens via
    Google's userinfo API) and adds stateless OAuth routes for the
    full authorization code flow with PKCE.
    """

    def __init__(
        self,
        hmac_key: bytes,
        client_id: str,
        client_secret: str | None = None,
        base_url: str = "http://localhost:8000",
        redirect_path: str = "/auth/callback",
        required_scopes: list[str] | None = None,
        resource_server_url: str | None = None,
        **kwargs,
    ):
        super().__init__(
            client_id=client_id,
            client_secret=client_secret,
            resource_server_url=resource_server_url,
            base_url=base_url,
            redirect_path=redirect_path,
            required_scopes=required_scopes or [],
            **kwargs,
        )
        self._hmac_key = hmac_key
        self._base_url = str(base_url).rstrip("/")
        self._callback_path = redirect_path
        self._scopes = required_scopes or []

    def get_routes(self, **kwargs) -> list[Route]:
        from mcp.server.auth.routes import create_protected_resource_routes

        protected_resource_routes = create_protected_resource_routes(
            resource_url=self.resource_server_url,
            authorization_servers=[self._base_url],
            scopes_supported=self._scopes,
            resource_name="Google Workspace MCP",
        )

        oauth_routes = [
            Route(
                "/.well-known/oauth-authorization-server",
                endpoint=self._handle_discovery,
                methods=["GET", "OPTIONS"],
            ),
            Route(
                "/register",
                endpoint=self._handle_register,
                methods=["POST", "OPTIONS"],
            ),
            Route(
                "/authorize",
                endpoint=self._handle_authorize,
                methods=["GET"],
            ),
            Route(
                self._callback_path,
                endpoint=self._handle_callback,
                methods=["GET"],
            ),
            Route(
                "/token",
                endpoint=self._handle_token,
                methods=["POST", "OPTIONS"],
            ),
        ]

        return protected_resource_routes + oauth_routes

    async def _handle_discovery(self, request: Request) -> Response:
        metadata = {
            "issuer": self._base_url,
            "authorization_endpoint": f"{self._base_url}/authorize",
            "token_endpoint": f"{self._base_url}/token",
            "registration_endpoint": f"{self._base_url}/register",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "scopes_supported": self._scopes,
        }
        return JSONResponse(metadata)

    async def _handle_register(self, request: Request) -> Response:
        if request.method == "OPTIONS":
            return Response(status_code=200)

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {"error": "invalid_client_metadata"}, status_code=400
            )

        client_id = secrets.token_urlsafe(32)
        response = dict(body)
        response["client_id"] = client_id
        response["client_id_issued_at"] = int(time.time())
        response["client_secret_expires_at"] = 0

        return JSONResponse(response, status_code=201)

    async def _handle_authorize(self, request: Request) -> Response:
        params = request.query_params
        client_state = params.get("state", "")
        code_challenge = params.get("code_challenge", "")
        redirect_uri = params.get("redirect_uri", "")

        if not client_state or not code_challenge or not redirect_uri:
            return JSONResponse(
                {
                    "error": "invalid_request",
                    "error_description": "missing required params: state, code_challenge, redirect_uri",
                },
                status_code=400,
            )

        server_state = encode_signed_state(
            hmac_key=self._hmac_key,
            client_state=client_state,
            client_redirect_uri=redirect_uri,
            code_challenge=code_challenge,
        )

        google_params = urlencode({
            "client_id": self._client_id,
            "redirect_uri": f"{self._base_url}{self._callback_path}",
            "response_type": "code",
            "scope": " ".join(self._scopes),
            "state": server_state,
            "access_type": "offline",
            "prompt": "consent",
        })

        return RedirectResponse(
            url=f"{GOOGLE_AUTH_URL}?{google_params}",
            status_code=302,
        )

    async def _handle_callback(self, request: Request) -> Response:
        params = request.query_params
        google_code = params.get("code", "")
        server_state = params.get("state", "")

        if not google_code or not server_state:
            return JSONResponse(
                {"error": "invalid_request", "error_description": "missing code or state"},
                status_code=400,
            )

        try:
            payload = decode_signed_state(self._hmac_key, server_state)
        except ValueError as exc:
            logger.warning("Invalid state in callback: %s", exc)
            return JSONResponse(
                {"error": "invalid_request", "error_description": f"invalid or expired state: {exc}"},
                status_code=400,
            )

        our_code = wrap_auth_code(google_code, payload["code_challenge"])

        redirect_params = urlencode({
            "code": our_code,
            "state": payload["client_state"],
        })
        return RedirectResponse(
            url=f"{payload['client_redirect_uri']}?{redirect_params}",
            status_code=302,
        )

    async def _handle_token(self, request: Request) -> Response:
        if request.method == "OPTIONS":
            return Response(status_code=200)

        form = await request.form()
        grant_type = form.get("grant_type", "")

        if grant_type == "authorization_code":
            return await self._handle_auth_code_exchange(form)
        elif grant_type == "refresh_token":
            return await self._handle_token_refresh(form)
        else:
            return JSONResponse(
                {"error": "unsupported_grant_type"},
                status_code=400,
            )

    async def _handle_auth_code_exchange(self, form: Any) -> Response:
        our_code = form.get("code", "")
        code_verifier = form.get("code_verifier", "")

        try:
            google_code, stored_challenge = unwrap_auth_code(our_code)
        except ValueError as exc:
            return JSONResponse(
                {"error": "invalid_grant", "error_description": str(exc)},
                status_code=400,
            )

        if not verify_pkce_s256(code_verifier, stored_challenge):
            return JSONResponse(
                {"error": "invalid_grant", "error_description": "code_verifier mismatch"},
                status_code=400,
            )

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "code": google_code,
                    "grant_type": "authorization_code",
                    "redirect_uri": f"{self._base_url}{self._callback_path}",
                },
            )

        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type="application/json",
        )

    async def _handle_token_refresh(self, form: Any) -> Response:
        refresh_token = form.get("refresh_token", "")

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "client_id": self._client_id,
                    "client_secret": self._client_secret,
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                },
            )

        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type="application/json",
        )
