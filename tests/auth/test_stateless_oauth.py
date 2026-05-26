import base64
import hashlib
import hmac as hmac_mod
import json
import time

import pytest


@pytest.fixture
def hmac_key():
    return bytes.fromhex("aa" * 32)


class TestHMACStateSigning:
    def test_roundtrip(self, hmac_key):
        """Sign a state token and verify it decodes back correctly."""
        from auth.stateless_oauth import encode_signed_state, decode_signed_state

        state = encode_signed_state(
            hmac_key=hmac_key,
            client_state="abc123",
            client_redirect_uri="http://localhost:3000/callback",
            code_challenge="challenge_value",
            ttl_seconds=600,
        )
        assert isinstance(state, str)

        payload = decode_signed_state(hmac_key, state)
        assert payload["client_state"] == "abc123"
        assert payload["client_redirect_uri"] == "http://localhost:3000/callback"
        assert payload["code_challenge"] == "challenge_value"

    def test_expired_state_rejected(self, hmac_key):
        """Expired state tokens must be rejected."""
        from auth.stateless_oauth import encode_signed_state, decode_signed_state

        state = encode_signed_state(
            hmac_key=hmac_key,
            client_state="abc",
            client_redirect_uri="http://localhost/cb",
            code_challenge="ch",
            ttl_seconds=-1,
        )
        with pytest.raises(ValueError, match="expired"):
            decode_signed_state(hmac_key, state)

    def test_tampered_signature_rejected(self, hmac_key):
        """Modifying the state token must fail HMAC verification."""
        from auth.stateless_oauth import encode_signed_state, decode_signed_state

        state = encode_signed_state(
            hmac_key=hmac_key,
            client_state="abc",
            client_redirect_uri="http://localhost/cb",
            code_challenge="ch",
            ttl_seconds=600,
        )
        raw = base64.urlsafe_b64decode(state + "==")
        tampered = bytes([raw[0] ^ 0xFF]) + raw[1:]
        tampered_state = base64.urlsafe_b64encode(tampered).rstrip(b"=").decode()

        with pytest.raises(ValueError, match="signature"):
            decode_signed_state(hmac_key, tampered_state)

    def test_wrong_key_rejected(self, hmac_key):
        """Verifying with a different key must fail."""
        from auth.stateless_oauth import encode_signed_state, decode_signed_state

        state = encode_signed_state(
            hmac_key=hmac_key,
            client_state="abc",
            client_redirect_uri="http://localhost/cb",
            code_challenge="ch",
            ttl_seconds=600,
        )
        wrong_key = bytes.fromhex("bb" * 32)
        with pytest.raises(ValueError, match="signature"):
            decode_signed_state(wrong_key, state)


class TestAuthCodeWrapping:
    def test_roundtrip(self):
        """Wrap and unwrap an auth code with a code challenge."""
        from auth.stateless_oauth import wrap_auth_code, unwrap_auth_code

        code = wrap_auth_code("google_auth_code_123", "challenge_abc")
        google_code, challenge = unwrap_auth_code(code)
        assert google_code == "google_auth_code_123"
        assert challenge == "challenge_abc"

    def test_invalid_format_rejected(self):
        """Auth codes without the separator must be rejected."""
        from auth.stateless_oauth import unwrap_auth_code

        bad_code = base64.urlsafe_b64encode(b"no_separator").rstrip(b"=").decode()
        with pytest.raises(ValueError, match="format"):
            unwrap_auth_code(bad_code)

    def test_bad_encoding_rejected(self):
        """Non-base64 auth codes must be rejected."""
        from auth.stateless_oauth import unwrap_auth_code

        with pytest.raises(ValueError, match="encoding"):
            unwrap_auth_code("!!!not-base64!!!")


class TestPKCEVerification:
    def test_valid_s256_verifier(self):
        """A correct code_verifier should pass PKCE S256 validation."""
        from auth.stateless_oauth import verify_pkce_s256

        verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
        digest = hashlib.sha256(verifier.encode()).digest()
        challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()

        assert verify_pkce_s256(verifier, challenge) is True

    def test_wrong_verifier_rejected(self):
        """A wrong code_verifier should fail PKCE S256 validation."""
        from auth.stateless_oauth import verify_pkce_s256

        assert verify_pkce_s256("wrong_verifier", "wrong_challenge") is False


from starlette.testclient import TestClient
from starlette.applications import Starlette


@pytest.fixture
def provider(hmac_key):
    from auth.stateless_oauth import StatelessOAuthProvider

    return StatelessOAuthProvider(
        hmac_key=hmac_key,
        client_id="google-client-id",
        client_secret="google-client-secret",
        base_url="http://localhost:8000",
        redirect_path="/auth/callback",
        required_scopes=["openid", "email"],
        resource_server_url="http://localhost:8000",
    )


@pytest.fixture
def client(provider):
    routes = provider.get_routes()
    app = Starlette(routes=routes)
    return TestClient(app, raise_server_exceptions=False)


class TestDiscoveryEndpoint:
    def test_returns_metadata(self, client):
        resp = client.get("/.well-known/oauth-authorization-server")
        assert resp.status_code == 200
        data = resp.json()
        assert data["issuer"] == "http://localhost:8000"
        assert data["authorization_endpoint"] == "http://localhost:8000/authorize"
        assert data["token_endpoint"] == "http://localhost:8000/token"
        assert data["registration_endpoint"] == "http://localhost:8000/register"
        assert "code" in data["response_types_supported"]
        assert "S256" in data["code_challenge_methods_supported"]


class TestRegisterEndpoint:
    def test_returns_client_id(self, client):
        resp = client.post("/register", json={
            "client_name": "Claude Code",
            "redirect_uris": ["http://localhost:3000/callback"],
        })
        assert resp.status_code == 201
        data = resp.json()
        assert "client_id" in data
        assert len(data["client_id"]) > 0
        assert data["client_name"] == "Claude Code"
        assert "client_id_issued_at" in data

    def test_rejects_non_post(self, client):
        resp = client.get("/register")
        assert resp.status_code == 405


class TestAuthorizeEndpoint:
    def test_redirects_to_google(self, client):
        resp = client.get(
            "/authorize",
            params={
                "state": "client-state-123",
                "code_challenge": "test-challenge",
                "code_challenge_method": "S256",
                "redirect_uri": "http://localhost:3000/callback",
                "client_id": "some-client-id",
                "response_type": "code",
            },
            follow_redirects=False,
        )
        assert resp.status_code == 302
        location = resp.headers["location"]
        assert location.startswith("https://accounts.google.com/o/oauth2/v2/auth")
        assert "client_id=google-client-id" in location
        assert "redirect_uri=" in location
        assert "state=" in location

    def test_rejects_missing_params(self, client):
        resp = client.get("/authorize", params={"state": "only-state"})
        assert resp.status_code == 400


class TestCallbackEndpoint:
    def test_redirects_to_client_with_wrapped_code(self, client, hmac_key):
        from auth.stateless_oauth import encode_signed_state

        server_state = encode_signed_state(
            hmac_key=hmac_key,
            client_state="original-client-state",
            client_redirect_uri="http://localhost:3000/callback",
            code_challenge="the-challenge",
            ttl_seconds=600,
        )

        resp = client.get(
            "/auth/callback",
            params={"code": "google-auth-code-xyz", "state": server_state},
            follow_redirects=False,
        )
        assert resp.status_code == 302
        location = resp.headers["location"]
        assert location.startswith("http://localhost:3000/callback")
        assert "state=original-client-state" in location
        assert "code=" in location

    def test_rejects_invalid_state(self, client):
        resp = client.get(
            "/auth/callback",
            params={"code": "some-code", "state": "bogus-state"},
            follow_redirects=False,
        )
        assert resp.status_code == 400


from unittest.mock import AsyncMock, patch


class TestTokenExchange:
    @pytest.mark.asyncio
    async def test_auth_code_exchange_calls_google(self, provider, hmac_key):
        """Token exchange should unwrap code, verify PKCE, and proxy to Google."""
        from auth.stateless_oauth import wrap_auth_code

        verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
        digest = hashlib.sha256(verifier.encode()).digest()
        challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()

        our_code = wrap_auth_code("google-code-abc", challenge)

        mock_response = AsyncMock()
        mock_response.content = json.dumps({
            "access_token": "ya29.mock-access-token",
            "refresh_token": "1//mock-refresh-token",
            "expires_in": 3599,
            "token_type": "Bearer",
        }).encode()
        mock_response.status_code = 200

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("auth.stateless_oauth.httpx.AsyncClient", return_value=mock_client):
            from starlette.datastructures import ImmutableMultiDict

            form = ImmutableMultiDict({
                "grant_type": "authorization_code",
                "code": our_code,
                "code_verifier": verifier,
                "client_id": "some-client",
            })

            resp = await provider._handle_auth_code_exchange(form)

        assert resp.status_code == 200
        body = json.loads(resp.body)
        assert body["access_token"] == "ya29.mock-access-token"
        assert body["refresh_token"] == "1//mock-refresh-token"

        call_args = mock_client.post.call_args
        assert call_args[0][0] == "https://oauth2.googleapis.com/token"
        assert call_args[1]["data"]["code"] == "google-code-abc"
        assert call_args[1]["data"]["client_id"] == "google-client-id"

    @pytest.mark.asyncio
    async def test_auth_code_exchange_rejects_bad_pkce(self, provider):
        """Token exchange must reject if code_verifier doesn't match challenge."""
        from auth.stateless_oauth import wrap_auth_code

        our_code = wrap_auth_code("google-code", "real-challenge")

        from starlette.datastructures import ImmutableMultiDict

        form = ImmutableMultiDict({
            "grant_type": "authorization_code",
            "code": our_code,
            "code_verifier": "wrong-verifier",
        })

        resp = await provider._handle_auth_code_exchange(form)
        assert resp.status_code == 400
        body = json.loads(resp.body)
        assert body["error"] == "invalid_grant"


class TestTokenRefresh:
    @pytest.mark.asyncio
    async def test_refresh_proxies_to_google(self, provider):
        """Refresh should proxy the refresh_token directly to Google."""
        mock_response = AsyncMock()
        mock_response.content = json.dumps({
            "access_token": "ya29.new-token",
            "expires_in": 3599,
            "token_type": "Bearer",
        }).encode()
        mock_response.status_code = 200

        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)

        with patch("auth.stateless_oauth.httpx.AsyncClient", return_value=mock_client):
            from starlette.datastructures import ImmutableMultiDict

            form = ImmutableMultiDict({
                "grant_type": "refresh_token",
                "refresh_token": "1//the-refresh-token",
            })

            resp = await provider._handle_token_refresh(form)

        assert resp.status_code == 200
        body = json.loads(resp.body)
        assert body["access_token"] == "ya29.new-token"

        call_args = mock_client.post.call_args
        assert call_args[1]["data"]["refresh_token"] == "1//the-refresh-token"
        assert call_args[1]["data"]["grant_type"] == "refresh_token"
