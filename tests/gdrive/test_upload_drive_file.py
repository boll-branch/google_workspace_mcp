"""
Unit tests for the upload_drive_file MCP tool.

Covers input validation, folder access pre-check, streaming local/URL
uploads, size cap enforcement, and the no-whole-file-read guarantee.
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from core.utils import UserInputError
from gdrive.drive_tools import upload_drive_file


def _unwrap(tool):
    """Unwrap a FunctionTool + decorator chain to the original async function."""
    fn = tool.fn if hasattr(tool, "fn") else tool
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upload_drive_file_both_inputs_raises():
    """Providing file_path and file_url together is rejected."""
    with pytest.raises(UserInputError, match="not both"):
        await _unwrap(upload_drive_file)(
            Mock(),
            user_google_email="user@example.com",
            file_name="report.pdf",
            file_path="/tmp/report.pdf",
            file_url="https://example.com/report.pdf",
        )


@pytest.mark.asyncio
async def test_upload_drive_file_no_inputs_raises():
    """Omitting both file_path and file_url is rejected."""
    with pytest.raises(UserInputError, match="either file_path or file_url"):
        await _unwrap(upload_drive_file)(
            Mock(),
            user_google_email="user@example.com",
            file_name="report.pdf",
        )
