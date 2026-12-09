from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routes.campaign import router as campaign_router
from api.routes.knowledge_base import router as kb_router
from api.routes.s3_signed_url import router as s3_router
from api.routes.workflow_recording import router as recording_router
from api.services.auth.depends import get_user
from api.services.filesystem.local import LocalFileSystem
from api.utils.storage_key import (
    assert_org_scoped_storage_key,
    validate_storage_key,
    validate_upload_filename,
)


def _make_user(*, user_id: int = 10, org_id: int = 10, is_superuser: bool = False):
    return SimpleNamespace(
        id=user_id,
        email=f"user{user_id}@example.com",
        selected_organization_id=org_id,
        provider_id=f"oss_{user_id}",
        is_superuser=is_superuser,
    )


def _make_app(router, user):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_user] = lambda: user
    return app


@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "/",
        "/etc/passwd",
        "/proc/self/environ",
        "../../../../etc/hostname.txt",
        "knowledge_base/10/../../../../etc/passwd",
        "campaigns/14/../../templates/x",
        "campaigns/10/../../campaigns/1/secret.csv",
        "recordings/10/rec1/../../../etc/passwd",
        "knowledge_base/10/doc/%2e%2e/secret.pdf",
        "knowledge_base/10/doc/%2E%2E/secret.pdf",
        "knowledge_base/10/doc/%252e%252e/secret.pdf",
        "knowledge_base/10/doc/%2fsecret.pdf",
        "knowledge_base/10/doc/%5csecret.pdf",
        "knowledge_base/10/doc\\..\\secret.pdf",
        "knowledge_base/10/doc/file\x00.pdf",
        "knowledge_base/10/doc/file%00.pdf",
        "knowledge_base/10/doc/file.pdf\n",
        "knowledge_base/10/doc/file.pdf%0a",
        "knowledge_base/10//file.pdf",
        "knowledge_base/10/./file.pdf",
        "knowledge_base/10/file.pdf/",
    ],
)
def test_validate_storage_key_rejects_traversal_and_malformed_keys(bad_key):
    with pytest.raises(ValueError):
        validate_storage_key(bad_key)


@pytest.mark.parametrize(
    "bad_filename",
    [
        "",
        "   ",
        ".",
        "..",
        "../etc/passwd",
        "sub/file.txt",
        "sub\\file.txt",
        "file\x00.txt",
        "file\n.txt",
        "%2e%2e.txt",
        "a%2fb.txt",
    ],
)
def test_validate_upload_filename_rejects_unsafe_names(bad_filename):
    with pytest.raises(ValueError):
        validate_upload_filename(bad_filename)


def test_validate_upload_filename_allows_normal_names():
    assert validate_upload_filename("Policy Guide (v2).pdf") == "Policy Guide (v2).pdf"
    assert validate_upload_filename("greeting_01.wav") == "greeting_01.wav"


def test_assert_org_scoped_storage_key_enforces_prefix_and_org():
    assert (
        assert_org_scoped_storage_key(
            "knowledge_base/10/doc-uuid/file.pdf",
            allowed_prefixes=("knowledge_base",),
            organization_id=10,
        )
        == "knowledge_base/10/doc-uuid/file.pdf"
    )
    with pytest.raises(PermissionError):
        assert_org_scoped_storage_key(
            "knowledge_base/1/doc-uuid/file.pdf",
            allowed_prefixes=("knowledge_base",),
            organization_id=10,
        )
    with pytest.raises(ValueError):
        assert_org_scoped_storage_key(
            "campaigns/10/file.csv",
            allowed_prefixes=("knowledge_base",),
            organization_id=10,
        )


@pytest.mark.parametrize(
    "bad_key",
    [
        "knowledge_base/10/../../../../etc/passwd",
        "campaigns/10/../../templates/x",
        "recordings/10/rec1/../../../secret.wav",
        "/etc/passwd",
        "knowledge_base/10/doc/%2e%2e/1/secret.pdf",
        "knowledge_base/10/doc/%252e%252e/1/secret.pdf",
        "knowledge_base/10/doc\\..\\secret.pdf",
        "knowledge_base/10/doc/file\x00.pdf",
        "knowledge_base/10/doc/file%00.pdf",
        "templates/10/x",
    ],
)
def test_s3_signed_url_rejects_traversal_and_invalid_keys(bad_key):
    client = TestClient(_make_app(s3_router, _make_user(org_id=10)))
    with patch("api.routes.s3_signed_url.storage_fs") as mock_storage:
        mock_storage.aget_signed_url = AsyncMock(return_value="https://signed.example")
        resp = client.get("/s3/signed-url", params={"key": bad_key})

    assert resp.status_code == 400
    mock_storage.aget_signed_url.assert_not_awaited()


def test_s3_signed_url_rejects_traversal_even_for_superuser():
    client = TestClient(_make_app(s3_router, _make_user(org_id=1, is_superuser=True)))
    with patch("api.routes.s3_signed_url.storage_fs") as mock_storage:
        mock_storage.aget_signed_url = AsyncMock(return_value="https://signed.example")
        resp = client.get(
            "/s3/signed-url",
            params={"key": "knowledge_base/1/../../../../etc/passwd"},
        )

    assert resp.status_code == 400
    mock_storage.aget_signed_url.assert_not_awaited()


@pytest.mark.parametrize(
    "cross_org_key",
    [
        "knowledge_base/1/doc-uuid/secret.pdf",
        "campaigns/1/contacts.csv",
        "recordings/1/greeting-1/audio.wav",
        "ambient-noise/1/wf/noise.wav",
    ],
)
def test_s3_signed_url_rejects_cross_org_keys_with_403(cross_org_key):
    client = TestClient(_make_app(s3_router, _make_user(org_id=10)))
    with patch("api.routes.s3_signed_url.storage_fs") as mock_storage:
        mock_storage.aget_signed_url = AsyncMock(return_value="https://signed.example")
        resp = client.get("/s3/signed-url", params={"key": cross_org_key})

    assert resp.status_code == 403
    mock_storage.aget_signed_url.assert_not_awaited()


def test_s3_signed_url_allows_valid_own_org_key():
    client = TestClient(_make_app(s3_router, _make_user(org_id=10)))
    with patch("api.routes.s3_signed_url.storage_fs") as mock_storage:
        mock_storage.aget_signed_url = AsyncMock(
            return_value="https://signed.example/ok"
        )
        resp = client.get(
            "/s3/signed-url",
            params={"key": "knowledge_base/10/doc-uuid/guide.pdf"},
        )

    assert resp.status_code == 200
    assert resp.json()["url"] == "https://signed.example/ok"


def test_s3_file_metadata_blocks_traversal_and_unauthorized_special_paths():
    client = TestClient(_make_app(s3_router, _make_user(org_id=10)))
    with (
        patch("api.routes.s3_signed_url.storage_fs") as mock_storage,
        patch("api.routes.s3_signed_url.db_client") as mock_db,
    ):
        mock_storage.aget_file_metadata = AsyncMock(return_value={"size": 123})
        mock_db.get_workflow_run = AsyncMock(return_value=None)

        resp_traversal = client.get(
            "/s3/file-metadata",
            params={"key": "voicemail_detections/../../../../etc/passwd"},
        )
        assert resp_traversal.status_code == 400

        resp_special = client.get(
            "/s3/file-metadata",
            params={"key": "voicemail_detections/other.wav"},
        )
        assert resp_special.status_code == 403

        resp_other_run = client.get(
            "/s3/file-metadata",
            params={"key": "recordings/999.wav"},
        )
        assert resp_other_run.status_code == 403
        mock_storage.aget_file_metadata.assert_not_awaited()


def test_knowledge_base_process_document_blocks_traversal_and_cross_org():
    client = TestClient(_make_app(kb_router, _make_user(org_id=10)))
    with (
        patch("api.routes.knowledge_base.db_client") as mock_db,
        patch("api.routes.knowledge_base.enqueue_document_processing") as mock_enq,
    ):
        mock_db.create_document = AsyncMock()
        mock_enq.return_value = None

        for bad_key in (
            "/proc/self/environ",
            "../../../../etc/hostname.txt",
            "knowledge_base/10/../../1/uuid/secret.pdf",
            "campaigns/10/file.csv",
        ):
            resp = client.post(
                "/knowledge-base/process-document",
                json={"document_uuid": "doc-1", "s3_key": bad_key},
            )
            assert resp.status_code == 400, bad_key

        resp_cross_org = client.post(
            "/knowledge-base/process-document",
            json={
                "document_uuid": "doc-1",
                "s3_key": "knowledge_base/1/doc-1/secret.pdf",
            },
        )
        assert resp_cross_org.status_code == 403
        mock_db.create_document.assert_not_awaited()


def test_knowledge_base_upload_url_rejects_traversal_filename():
    client = TestClient(_make_app(kb_router, _make_user(org_id=10)))
    with patch("api.routes.knowledge_base.storage_fs") as mock_storage:
        mock_storage.aget_presigned_put_url = AsyncMock(
            return_value="https://upload.example"
        )
        resp = client.post(
            "/knowledge-base/upload-url",
            json={"filename": "../../etc/passwd", "mime_type": "text/plain"},
        )
    assert resp.status_code == 400
    mock_storage.aget_presigned_put_url.assert_not_awaited()


def test_workflow_recording_routes_block_traversal_and_cross_org():
    client = TestClient(_make_app(recording_router, _make_user(org_id=10)))
    with (
        patch("api.routes.workflow_recording.storage_fs") as mock_storage,
        patch("api.routes.workflow_recording.db_client") as mock_db,
    ):
        mock_storage.aget_presigned_put_url = AsyncMock(
            return_value="https://upload.example"
        )
        mock_db.create_recording = AsyncMock()

        resp_upload = client.post(
            "/workflow-recordings/upload-url",
            json={
                "files": [
                    {
                        "filename": "../escape.wav",
                        "mime_type": "audio/wav",
                        "file_size": 100,
                    }
                ]
            },
        )
        assert resp_upload.status_code == 400

        resp_traversal = client.post(
            "/workflow-recordings/",
            json={
                "recordings": [
                    {
                        "recording_id": "rec1",
                        "transcript": "hi",
                        "storage_key": "recordings/10/rec1/../../1/rec2/secret.wav",
                    }
                ]
            },
        )
        assert resp_traversal.status_code == 400

        resp_cross_org = client.post(
            "/workflow-recordings/",
            json={
                "recordings": [
                    {
                        "recording_id": "rec1",
                        "transcript": "hi",
                        "storage_key": "recordings/1/rec1/secret.wav",
                    }
                ]
            },
        )
        assert resp_cross_org.status_code == 403
        mock_db.create_recording.assert_not_awaited()


def test_campaign_source_download_url_blocks_traversal():
    client = TestClient(_make_app(campaign_router, _make_user(org_id=10)))
    fake_campaign = SimpleNamespace(
        id=5,
        source_type="csv",
        source_id="campaigns/10/../../campaigns/1/secret.csv",
    )
    with (
        patch("api.routes.campaign.db_client") as mock_db,
        patch("api.routes.campaign.storage_fs") as mock_storage,
    ):
        mock_db.get_campaign = AsyncMock(return_value=fake_campaign)
        mock_storage.aget_signed_url = AsyncMock(return_value="https://signed.example")
        resp = client.get("/campaign/5/source-download-url")

    assert resp.status_code == 400
    mock_storage.aget_signed_url.assert_not_awaited()


def test_local_filesystem_blocks_path_escape(tmp_path):
    fs = SimpleNamespace(base_path=str(tmp_path))
    with pytest.raises(ValueError):
        LocalFileSystem._get_full_path(fs, "../../etc/passwd")
    with pytest.raises(ValueError):
        LocalFileSystem._get_full_path(fs, "/etc/passwd")
    resolved = LocalFileSystem._get_full_path(fs, "recordings/10/rec1/file.wav")
    assert resolved.startswith(str(tmp_path.resolve()))
