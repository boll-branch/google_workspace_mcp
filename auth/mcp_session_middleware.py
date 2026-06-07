"""
MCP Session Middleware

This middleware intercepts MCP requests and sets the session context
for use by tool functions.
"""

import json
import logging
from typing import Callable, Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from auth.oauth21_session_store import (
    SessionContext,
    SessionContextManager,
    extract_session_from_headers,
)

try:
    from opentelemetry import trace
    _tracer = trace.get_tracer("mcp-google-workspace")
except ImportError:
    _tracer = None

logger = logging.getLogger(__name__)


def _parse_jsonrpc(body: bytes) -> tuple:
    """Parse a JSON-RPC envelope to extract method, tool name, and request ID."""
    try:
        envelope = json.loads(body)
    except (json.JSONDecodeError, ValueError):
        return "", "", ""
    method = envelope.get("method", "") or ""
    request_id = ""
    raw_id = envelope.get("id")
    if raw_id is not None:
        request_id = str(raw_id)
    tool = ""
    if method == "tools/call":
        params = envelope.get("params") or {}
        tool = params.get("name", "") or ""
    return method, tool, request_id


class MCPSessionMiddleware(BaseHTTPMiddleware):
    """
    Middleware that extracts session information from requests and makes it
    available to MCP tool functions via context variables.
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Any:
        """Process request and set session context."""

        logger.debug(
            "MCPSessionMiddleware processing request: %s %s",
            request.method,
            request.url.path,
        )

        # Skip non-MCP paths
        if not request.url.path.startswith("/mcp"):
            logger.debug("Skipping non-MCP path: %s", request.url.path)
            return await call_next(request)

        # ── Per-request telemetry: buffer body and parse JSON-RPC ───────
        mcp_method = ""
        mcp_tool = ""
        mcp_request_id = ""
        if request.method == "POST":
            body = await request.body()
            if body:
                mcp_method, mcp_tool, mcp_request_id = _parse_jsonrpc(body)

        session_context = None

        try:
            # Extract session information
            headers = dict(request.headers)
            session_id = extract_session_from_headers(headers)

            # Try to get OAuth 2.1 auth context from FastMCP
            auth_context = None
            user_email = None
            user_sub = None
            mcp_session_id = None
            # Check for FastMCP auth context
            if hasattr(request.state, "auth"):
                auth_context = request.state.auth
                # Extract user identity from auth claims if available
                if hasattr(auth_context, "claims") and auth_context.claims:
                    user_email = auth_context.claims.get("email")
                    user_sub = auth_context.claims.get("sub")

            # Check for FastMCP session ID (from streamable HTTP transport)
            if hasattr(request.state, "session_id"):
                mcp_session_id = request.state.session_id
                logger.debug("Found FastMCP session ID: %s", mcp_session_id)

            # SECURITY: Do not decode JWT without verification
            # User email must come from verified sources only (FastMCP auth context)

            # ── Emit OTel span + structured log for authenticated /mcp requests ──
            _emit_telemetry(
                user_email=user_email or "",
                user_sub=user_sub or "",
                mcp_method=mcp_method,
                mcp_tool=mcp_tool,
                mcp_request_id=mcp_request_id,
            )

            # Build session context
            if session_id or auth_context or user_email or mcp_session_id:
                # Create session ID hierarchy: explicit session_id > Google user session > FastMCP session
                effective_session_id = session_id
                if not effective_session_id and user_email:
                    effective_session_id = f"google_{user_email}"
                elif not effective_session_id and mcp_session_id:
                    effective_session_id = mcp_session_id

                session_context = SessionContext(
                    session_id=effective_session_id,
                    user_id=user_email
                    or (auth_context.user_id if auth_context else None),
                    auth_context=auth_context,
                    request=request,
                    metadata={
                        "path": request.url.path,
                        "method": request.method,
                        "user_email": user_email,
                        "mcp_session_id": mcp_session_id,
                    },
                )

                logger.debug(
                    "MCP request with session: session_id=%s, user_id=%s, path=%s",
                    session_context.session_id,
                    session_context.user_id,
                    request.url.path,
                )

            # Process request with session context
            with SessionContextManager(session_context):
                response = await call_next(request)
                return response

        except Exception as e:
            logger.error("Error in MCP session middleware: %s", e)
            # Continue without session context
            return await call_next(request)


def _emit_telemetry(
    *,
    user_email: str,
    user_sub: str,
    mcp_method: str,
    mcp_tool: str,
    mcp_request_id: str,
) -> None:
    """Create an OTel span and emit a structured log line for an MCP request."""
    if _tracer is not None:
        span = trace.get_current_span()
        if span is None or not span.is_recording():
            span = _tracer.start_span("mcp.request")
        if span.is_recording():
            if user_email:
                span.set_attribute("user.email", user_email)
            if user_sub:
                span.set_attribute("user.sub", user_sub)
            span.set_attribute("mcp.method", mcp_method)
            if mcp_tool:
                span.set_attribute("mcp.tool", mcp_tool)
            if mcp_request_id:
                span.set_attribute("mcp.request_id", mcp_request_id)
            span.end()

    logger.info(
        "mcp.request",
        extra={
            "user_email": user_email,
            "user_sub": user_sub,
            "mcp_method": mcp_method,
            "mcp_tool": mcp_tool,
            "mcp_request_id": mcp_request_id,
        },
    )
