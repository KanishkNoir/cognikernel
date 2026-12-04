"""Fingerprint model files in install and diagnostics, with read-only runtime lookup."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path

_log = logging.getLogger(__name__)
_MANIFEST_NAME = "artifact-fingerprints.json"

# Checksums distributed with the install-heads release.
HEADS_RELEASE_URL = "https://github.com/KanishkNoir/cognikernel/releases/download/heads-v1"
HEADS_RELEASE_ASSETS: dict[str, list[tuple[str, str, str]]] = {
    "salience_v2": [
        ("salience_v2-body.onnx", "body.onnx",
         "551dff21e4bef79a7cc6f7f196d6f8a836a9752cce49617e20cdced93907f7a8"),
        ("salience_v2-tokenizer.json", "tokenizer.json",
         "de2a1b8d1aee816739bc3ca0125a473a080bf05311c640f63bc22099527b1c6b"),
    ],
    "supersession_xenc": [
        ("supersession_xenc-body.onnx", "body.onnx",
         "0eed82dbda0c3da3fcb64e1c6175602df106a92479ec0e06aef8f79553378ef6"),
        ("supersession_xenc-tokenizer.json", "tokenizer.json",
         "851ca67100d372ca3ae031a6abd168f53489eebfd7d89523f35c5c9b4d372c3c"),
        ("supersession_xenc-threshold.json", "threshold.json",
         "cc6087b344be54772989e8b6264800f7d2dc09d944080ee74fd5c58f0911dc9d"),
    ],
}



def file_sha256(path: Path) -> str | None:
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        _log.warning("model_artifact.fingerprint_unavailable: %s", path.name)
        return None


def supersession_threshold_file(directory: Path) -> Path | None:
    """Locate the same threshold file for loader and diagnostics."""
    return next((p for p in (directory / "threshold.json", directory.parent / "threshold.json")
                 if p.is_file()), None)


def _signature(directory: Path, path: Path) -> list:
    info = path.stat()
    return [
        os.path.relpath(path, directory), info.st_ino, info.st_size,
        info.st_mtime_ns, info.st_ctime_ns,
    ]


def model_fingerprints(directory: Path, *, cross_encoder: bool = False, refresh: bool = False) -> dict[str, str]:
    """Read valid cached digests. Refresh only during install or a diagnostic."""
    manifest = directory / _MANIFEST_NAME
    try:
        previous = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = {}
    if not isinstance(previous, dict):
        previous = {}

    files = {"body.onnx": directory / "body.onnx", "tokenizer.json": directory / "tokenizer.json"}
    if cross_encoder:
        threshold_file = supersession_threshold_file(directory)
        if threshold_file is not None:
            files["threshold.json"] = threshold_file

    verified: dict[str, str] = {}
    records: dict[str, dict] = {}
    for name, path in files.items():
        try:
            signature = _signature(directory, path)
            cached = previous.get(name, {})
            digest = cached.get("sha256") if isinstance(cached, dict) and cached.get("stat") == signature else None
            if refresh:
                digest = file_sha256(path)
                if digest is None or _signature(directory, path) != signature:
                    continue
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                continue
            verified[name] = digest
            records[name] = {"stat": signature, "sha256": digest}
        except OSError:
            continue  # A missing model is an ordinary optional fallback.

    if refresh and records and records != previous:
        _save_fingerprints(manifest, records)
    return verified


def _save_fingerprints(path: Path, records: dict) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(records, stream, sort_keys=True, separators=(",", ":"))
        temporary.replace(path)
    except OSError:
        _log.warning("model_artifact.fingerprint_cache_unavailable: %s", path)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                _log.warning("model_artifact.fingerprint_cache_cleanup_failed: %s", temporary)


def release_match(model: str, digests: dict[str, str]) -> str:
    """Compare observed content with the release manifest."""
    expected = {name: sha for _, name, sha in HEADS_RELEASE_ASSETS[model]}
    if any(name in digests and digests[name] != sha for name, sha in expected.items()):
        return "custom"
    if all(digests.get(name) == sha for name, sha in expected.items()):
        return "release-pinned"
    return "unverified"


def describe_model_fingerprints(model: str, digests: dict[str, str]) -> str:
    values = ", ".join(f"{name} sha256={digest}" for name, digest in sorted(digests.items()))
    return f"{release_match(model, digests)} ({values})" if values else "unverified"
