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
