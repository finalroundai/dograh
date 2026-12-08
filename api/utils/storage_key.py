"""Validation and normalization helpers for object-storage keys and filenames.

Rejects path traversal segments, leading/trailing slashes, empty path segments,
backslashes, ASCII control characters (including NUL/CR/LF), and percent-encoded
forms of those characters (including multi-encoded variants) before any storage
key is authorized, signed, read, or written.
"""

from __future__ import annotations

import posixpath
import re
from typing import Optional
from urllib.parse import unquote

ORG_SCOPED_STORAGE_PREFIXES = ("campaigns", "knowledge_base", "ambient-noise")

# Percent-encoded ASCII control characters (%00-%1f, %7f) and path-significant
# characters (%2e='.', %2f='/', %5c='\').
_ENCODED_UNSAFE_RE = re.compile(r"%(?:0[0-9a-fA-F]|1[0-9a-fA-F]|7[fF]|2[eEfF]|5[cC])")
_RECORDING_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_MAX_UNQUOTE_PASSES = 3


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _check_traversal_and_specials(raw: str, *, allow_slashes: bool) -> None:
    if not isinstance(raw, str) or not raw:
        raise ValueError("Storage key must be a non-empty string")

    if _has_control_chars(raw):
        raise ValueError("Storage key contains control characters")

    if "\\" in raw:
        raise ValueError("Storage key must not contain backslashes")

    if _ENCODED_UNSAFE_RE.search(raw):
        raise ValueError("Storage key contains forbidden percent-encoded sequences")

    candidates = [raw]
    decoded = raw
    for _ in range(_MAX_UNQUOTE_PASSES):
        next_decoded = unquote(decoded)
        if next_decoded == decoded:
            break
        candidates.append(next_decoded)
        decoded = next_decoded

    for candidate in candidates:
        if _has_control_chars(candidate):
            raise ValueError("Storage key contains encoded control characters")
        if "\\" in candidate:
            raise ValueError("Storage key contains encoded backslashes")
        if not allow_slashes and "/" in candidate:
            raise ValueError("Filename must not contain path separators")
        if candidate.startswith("/") or candidate.endswith("/"):
            raise ValueError("Storage key must not start or end with '/'")
        segments = candidate.split("/")
        for seg in segments:
            if not seg or seg in (".", ".."):
                raise ValueError("Storage key contains invalid path segment")


def validate_storage_key(key: str) -> str:
    """Validate an S3/MinIO object key and return it if strictly canonical.

    Raises:
        ValueError: If the key is empty, non-canonical, contains traversal
            segments, leading/trailing/double slashes, backslashes, control
            characters, or percent-encoded traversal/separator/control bytes.
    """
    _check_traversal_and_specials(key, allow_slashes=True)

    normalized = posixpath.normpath(key)
    if normalized != key or normalized in (".", "..") or normalized.startswith("../"):
        raise ValueError("Storage key is not in canonical normalized form")

    return key


def validate_upload_filename(filename: str) -> str:
    """Validate a single-segment upload filename.

    Raises:
        ValueError: If the filename is empty, whitespace-only, contains path
            separators, traversal segments, control characters, or forbidden
            percent-encoded sequences.
    """
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename must be a non-empty string")

    _check_traversal_and_specials(filename, allow_slashes=False)

    if filename.strip() in (".", ".."):
        raise ValueError("Filename must not be a dot segment")

    return filename


def extract_org_id_from_storage_key(
    key: str,
    *,
    allowed_prefixes: tuple[str, ...] = ORG_SCOPED_STORAGE_PREFIXES,
    include_recordings: bool = True,
) -> Optional[int]:
    """Extract an organization ID from a validated org-scoped storage key.

    Matches canonical keys of the form ``{prefix}/{org_id}/...`` for prefixes in
    *allowed_prefixes*, plus ``recordings/{org_id}/{recording_id}/...`` when
    *include_recordings* is True (requiring a fourth segment so legacy workflow
    run artifacts such as ``recordings/{run_id}/user.wav`` are never treated as
    org-scoped keys).

    Returns ``None`` when the key fails canonical validation or does not match
    an allowed org-scoped prefix.
    """
    try:
        validate_storage_key(key)
    except ValueError:
        return None

    parts = key.split("/")
    if (
        len(parts) >= 3
        and parts[0] in allowed_prefixes
        and parts[1].isascii()
        and parts[1].isdigit()
    ):
        org_id = int(parts[1])
        return org_id if org_id > 0 else None

    if (
        include_recordings
        and len(parts) >= 4
        and parts[0] == "recordings"
        and parts[1].isascii()
        and parts[1].isdigit()
        and _RECORDING_ID_RE.fullmatch(parts[2])
    ):
        org_id = int(parts[1])
        return org_id if org_id > 0 else None

    return None


def assert_org_scoped_storage_key(
    key: str,
    *,
    allowed_prefixes: tuple[str, ...],
    organization_id: int,
    is_superuser: bool = False,
) -> str:
    """Validate that *key* is canonical and scoped to *organization_id*.

    Raises:
        ValueError: If *key* is malformed, contains traversal/encoded specials,
            or does not match *allowed_prefixes* (callers should map to HTTP 400).
        PermissionError: If *key* belongs to another organization and the caller
            is not a superuser (callers should map to HTTP 403).
    """
    canonical = validate_storage_key(key)
    include_recordings = "recordings" in allowed_prefixes
    non_recording_prefixes = tuple(p for p in allowed_prefixes if p != "recordings")
    org_id = extract_org_id_from_storage_key(
        canonical,
        allowed_prefixes=non_recording_prefixes,
        include_recordings=include_recordings,
    )
    if org_id is None:
        raise ValueError("Invalid storage key format or disallowed prefix")

    prefix = canonical.split("/", 1)[0]
    expected_prefix = f"{prefix}/{org_id}/"
    if not canonical.startswith(expected_prefix):
        raise ValueError("Storage key escaped organization prefix")

    if not is_superuser and org_id != organization_id:
        raise PermissionError("Access denied")

    return canonical
