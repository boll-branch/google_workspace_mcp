import pytest
from auth.oauth_config import OAuthConfig


def test_stateless_mode_requires_hmac_key(monkeypatch):
    """Stateless mode must fail if OAUTH_STATE_HMAC_KEY is not set."""
    monkeypatch.setenv("WORKSPACE_MCP_STATELESS_MODE", "true")
    monkeypatch.setenv("MCP_ENABLE_OAUTH21", "true")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "test-client-id")
    monkeypatch.delenv("OAUTH_STATE_HMAC_KEY", raising=False)

    with pytest.raises(ValueError, match="OAUTH_STATE_HMAC_KEY"):
        OAuthConfig()


def test_stateless_mode_rejects_short_hmac_key(monkeypatch):
    """HMAC key must be exactly 64 hex chars (32 bytes)."""
    monkeypatch.setenv("WORKSPACE_MCP_STATELESS_MODE", "true")
    monkeypatch.setenv("MCP_ENABLE_OAUTH21", "true")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("OAUTH_STATE_HMAC_KEY", "abcd1234")

    with pytest.raises(ValueError, match="64-char hex"):
        OAuthConfig()


def test_stateless_mode_accepts_valid_hmac_key(monkeypatch):
    """Valid 64-char hex key should be accepted."""
    monkeypatch.setenv("WORKSPACE_MCP_STATELESS_MODE", "true")
    monkeypatch.setenv("MCP_ENABLE_OAUTH21", "true")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "test-client-id")
    monkeypatch.setenv("OAUTH_STATE_HMAC_KEY", "a" * 64)

    cfg = OAuthConfig()
    assert cfg.stateless_mode is True
    assert cfg.oauth_state_hmac_key == "a" * 64


def test_hmac_key_ignored_when_stateless_disabled(monkeypatch):
    """HMAC key validation should not run when stateless mode is off."""
    monkeypatch.setenv("WORKSPACE_MCP_STATELESS_MODE", "false")
    monkeypatch.setenv("MCP_ENABLE_OAUTH21", "true")
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "test-client-id")
    monkeypatch.delenv("OAUTH_STATE_HMAC_KEY", raising=False)

    cfg = OAuthConfig()
    assert cfg.stateless_mode is False
