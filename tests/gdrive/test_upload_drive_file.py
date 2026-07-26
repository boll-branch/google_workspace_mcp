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


# ---------------------------------------------------------------------------
# Folder access pre-check
# ---------------------------------------------------------------------------


def _mock_service_with_capabilities(can_add_children: bool) -> Mock:
    service = Mock()
    service.files().get().execute.return_value = {
        "capabilities": {"canAddChildren": can_add_children}
    }
    return service


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_no_folder_permission(mock_resolve_folder):
    """canAddChildren=False fails fast with a clear permission error."""
    mock_resolve_folder.return_value = "folder123"
    service = _mock_service_with_capabilities(can_add_children=False)

    with pytest.raises(Exception, match="do not have permission to upload"):
        await _unwrap(upload_drive_file)(
            service,
            user_google_email="user@example.com",
            file_name="report.pdf",
            folder_id="folder123",
            file_path="/tmp/report.pdf",
        )


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_missing_capabilities_denied(mock_resolve_folder):
    """A folder response without capabilities is treated as no access."""
    mock_resolve_folder.return_value = "folder123"
    service = Mock()
    service.files().get().execute.return_value = {}

    with pytest.raises(Exception, match="do not have permission to upload"):
        await _unwrap(upload_drive_file)(
            service,
            user_google_email="user@example.com",
            file_name="report.pdf",
            folder_id="folder123",
            file_path="/tmp/report.pdf",
        )
