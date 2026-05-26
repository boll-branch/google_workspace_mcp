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
