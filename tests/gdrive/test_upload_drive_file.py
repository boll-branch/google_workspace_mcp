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

    with pytest.raises(PermissionError, match="do not have permission to upload"):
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

    with pytest.raises(PermissionError, match="do not have permission to upload"):
        await _unwrap(upload_drive_file)(
            service,
            user_google_email="user@example.com",
            file_name="report.pdf",
            folder_id="folder123",
            file_path="/tmp/report.pdf",
        )


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_owned_root_without_capabilities(
    mock_resolve_folder, tmp_path, monkeypatch
):
    """Owned folder without capabilities key (e.g. My Drive root) allows upload."""
    monkeypatch.setenv("ALLOWED_FILE_DIRS", str(tmp_path))
    mock_resolve_folder.return_value = "root"
    source = tmp_path / "report.pdf"
    source.write_bytes(b"x" * 1024)

    service = Mock()
    # Folder metadata has ownedByMe=True but no capabilities key
    service.files().get().execute.return_value = {"ownedByMe": True}
    service.files().create().execute.return_value = {
        "id": "file123",
        "name": "report.pdf",
        "webViewLink": "https://drive.google.com/file/d/file123/view",
    }

    result = await _unwrap(upload_drive_file)(
        service,
        user_google_email="user@example.com",
        file_name="report.pdf",
        folder_id="root",
        mime_type="application/pdf",
        file_path=str(source),
    )

    assert "Successfully uploaded" in result


# ---------------------------------------------------------------------------
# Local file path uploads
# ---------------------------------------------------------------------------


def _mock_upload_service() -> Mock:
    """Service mock where the folder pre-check passes and create() succeeds."""
    service = Mock()
    service.files().get().execute.return_value = {
        "capabilities": {"canAddChildren": True}
    }
    service.files().create().execute.return_value = {
        "id": "file123",
        "name": "report.pdf",
        "webViewLink": "https://drive.google.com/file/d/file123/view",
    }
    return service


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_local_path_success(
    mock_resolve_folder, tmp_path, monkeypatch
):
    """A local file uploads via a streaming handle and returns confirmation."""
    monkeypatch.setenv("ALLOWED_FILE_DIRS", str(tmp_path))
    mock_resolve_folder.return_value = "folder123"
    source = tmp_path / "report.pdf"
    source.write_bytes(b"x" * 1024)
    service = _mock_upload_service()

    result = await _unwrap(upload_drive_file)(
        service,
        user_google_email="user@example.com",
        file_name="report.pdf",
        folder_id="folder123",
        mime_type="application/pdf",
        file_path=str(source),
    )

    assert "Successfully uploaded file 'report.pdf'" in result
    assert "file123" in result
    create_kwargs = service.files().create.call_args.kwargs
    assert create_kwargs["supportsAllDrives"] is True
    assert create_kwargs["body"]["parents"] == ["folder123"]


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_uses_resumable_chunked_upload(
    mock_resolve_folder, tmp_path, monkeypatch
):
    """The upload uses MediaIoBaseUpload with resumable=True and 5MB chunks."""
    from gdrive.drive_tools import UPLOAD_CHUNK_SIZE_BYTES

    monkeypatch.setenv("ALLOWED_FILE_DIRS", str(tmp_path))
    mock_resolve_folder.return_value = "folder123"
    source = tmp_path / "big.bin"
    source.write_bytes(b"x" * 1024)
    service = _mock_upload_service()

    with patch("gdrive.drive_tools.MediaIoBaseUpload") as mock_media:
        await _unwrap(upload_drive_file)(
            service,
            user_google_email="user@example.com",
            file_name="big.bin",
            file_path=str(source),
        )

    media_kwargs = mock_media.call_args.kwargs
    assert media_kwargs["resumable"] is True
    assert media_kwargs["chunksize"] == UPLOAD_CHUNK_SIZE_BYTES


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_never_reads_into_memory(
    mock_resolve_folder, tmp_path, monkeypatch
):
    """The whole file is never loaded into memory (no Path.read_bytes)."""
    from pathlib import Path as _Path

    monkeypatch.setenv("ALLOWED_FILE_DIRS", str(tmp_path))
    mock_resolve_folder.return_value = "folder123"
    source = tmp_path / "big.bin"
    source.write_bytes(b"x" * 1024)
    service = _mock_upload_service()

    def _fail_read_bytes(self):
        raise AssertionError("read_bytes() must not be used for uploads")

    monkeypatch.setattr(_Path, "read_bytes", _fail_read_bytes)

    result = await _unwrap(upload_drive_file)(
        service,
        user_google_email="user@example.com",
        file_name="big.bin",
        file_path=str(source),
    )
    assert "Successfully uploaded" in result


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_exceeds_size_cap(
    mock_resolve_folder, tmp_path, monkeypatch
):
    """Files over DRIVE_MAX_UPLOAD_BYTES are rejected with an actionable error."""
    monkeypatch.setenv("ALLOWED_FILE_DIRS", str(tmp_path))
    monkeypatch.setattr("gdrive.drive_tools.DRIVE_MAX_UPLOAD_BYTES", 10)
    mock_resolve_folder.return_value = "folder123"
    source = tmp_path / "big.bin"
    source.write_bytes(b"x" * 100)
    service = _mock_upload_service()

    with pytest.raises(UserInputError, match="DRIVE_MAX_UPLOAD_BYTES"):
        await _unwrap(upload_drive_file)(
            service,
            user_google_email="user@example.com",
            file_name="big.bin",
            file_path=str(source),
        )


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_nonexistent_path(
    mock_resolve_folder, tmp_path, monkeypatch
):
    """A missing local file raises an error naming the path."""
    monkeypatch.setenv("ALLOWED_FILE_DIRS", str(tmp_path))
    mock_resolve_folder.return_value = "folder123"
    service = _mock_upload_service()

    with pytest.raises(Exception, match="does not exist"):
        await _unwrap(upload_drive_file)(
            service,
            user_google_email="user@example.com",
            file_name="ghost.bin",
            file_path=str(tmp_path / "ghost.bin"),
        )


# ---------------------------------------------------------------------------
# URL uploads
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@patch("gdrive.drive_tools._stream_url_with_validation", new_callable=AsyncMock)
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_url_success(mock_resolve_folder, mock_stream):
    """An https URL is streamed to a temp file and uploaded."""
    mock_resolve_folder.return_value = "folder123"

    async def _fake_stream(url, write_chunk):
        await write_chunk(b"x" * 1024)
        return 1024, "application/pdf"

    mock_stream.side_effect = _fake_stream
    service = _mock_upload_service()

    result = await _unwrap(upload_drive_file)(
        service,
        user_google_email="user@example.com",
        file_name="report.pdf",
        folder_id="folder123",
        file_url="https://example.com/report.pdf",
    )

    assert "Successfully uploaded" in result
    mock_stream.assert_awaited_once()
    assert mock_stream.call_args.args[0] == "https://example.com/report.pdf"


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_url_bad_scheme(mock_resolve_folder):
    """Non-http(s) schemes on file_url are rejected."""
    mock_resolve_folder.return_value = "folder123"
    service = _mock_upload_service()

    with pytest.raises(UserInputError, match="Unsupported URL scheme"):
        await _unwrap(upload_drive_file)(
            service,
            user_google_email="user@example.com",
            file_name="report.pdf",
            file_url="ftp://example.com/report.pdf",
        )


@pytest.mark.asyncio
@patch("gdrive.drive_tools._stream_url_with_validation", new_callable=AsyncMock)
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_url_exceeds_size_cap(
    mock_resolve_folder, mock_stream, monkeypatch
):
    """URL downloads that exceed the cap are rejected mid-stream."""
    monkeypatch.setattr("gdrive.drive_tools.DRIVE_MAX_UPLOAD_BYTES", 10)
    mock_resolve_folder.return_value = "folder123"

    async def _fake_stream(url, write_chunk):
        await write_chunk(b"x" * 100)
        return 100, None

    mock_stream.side_effect = _fake_stream
    service = _mock_upload_service()

    with pytest.raises(UserInputError, match="DRIVE_MAX_UPLOAD_BYTES"):
        await _unwrap(upload_drive_file)(
            service,
            user_google_email="user@example.com",
            file_name="big.bin",
            file_url="https://example.com/big.bin",
        )


# ---------------------------------------------------------------------------
# API error propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@patch("gdrive.drive_tools.resolve_folder_id", new_callable=AsyncMock)
async def test_upload_drive_file_403_on_upload(
    mock_resolve_folder, tmp_path, monkeypatch
):
    """A Drive 403 during upload propagates as HttpError for the
    handle_http_errors decorator to translate into a friendly message."""
    from googleapiclient.errors import HttpError

    monkeypatch.setenv("ALLOWED_FILE_DIRS", str(tmp_path))
    mock_resolve_folder.return_value = "folder123"
    source = tmp_path / "report.pdf"
    source.write_bytes(b"x" * 16)

    service = Mock()
    service.files().get().execute.return_value = {
        "capabilities": {"canAddChildren": True}
    }
    resp = Mock(status=403, reason="Forbidden")
    service.files().create().execute.side_effect = HttpError(
        resp, b'{"error": {"message": "insufficient permissions"}}'
    )

    with pytest.raises(HttpError):
        await _unwrap(upload_drive_file)(
            service,
            user_google_email="user@example.com",
            file_name="report.pdf",
            file_path=str(source),
        )
