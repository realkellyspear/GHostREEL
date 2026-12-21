# SPDX-License-Identifier: MIT
"""Normalized two-layer bundle store wired into ~/.ghost/suite_paths.json."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import requests

from reel import paths as reel_paths

GIB = 1024 ** 3
OS_DRIVE_RESERVE_BYTES = 15 * GIB
OTHER_DRIVE_RESERVE_BYTES = 2 * GIB
DOWNLOAD_BUFFER_FACTOR = 1.15
DOWNLOAD_CHUNK_SIZE = 512 * 1024

DEFAULT_MANIFEST_PATH = reel_paths.resolve_resource("catalog/bundles.json")
DEFAULT_MEDIA_ROOT = reel_paths.get_data_dir() / "models"
SUITE_PATHS_FILE = Path.home() / ".ghost" / "suite_paths.json"


class DiskSpaceError(RuntimeError):
    """Raised when a download would breach the free-space safety guard."""


def _canonical_key(path: Path | str) -> str:
    resolved = os.path.realpath(str(path))
    return resolved.lower() if os.name == "nt" else resolved


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


def load_suite_registry(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    """Read ~/.ghost/suite_paths.json safely, returning an empty dict if absent."""
    target = Path(registry_path) if registry_path is not None else SUITE_PATHS_FILE
    try:
        if not target.is_file():
            return {}
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_suite_registry(
    updates: Dict[str, Any],
    registry_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Atomically merge updates into suite_paths.json while preserving unknown keys."""
    target = Path(registry_path) if registry_path is not None else SUITE_PATHS_FILE
    payload = load_suite_registry(target)
    payload.update(updates)
    _atomic_write_json(target, payload)
    return payload


def _dedupe_paths(paths: Iterable[Path | str]) -> List[Path]:
    result: List[Path] = []
    seen: Set[str] = set()
    for item in paths:
        text = str(item or "").strip()
        if not text:
            continue
        key = _canonical_key(text)
        if key not in seen:
            seen.add(key)
            result.append(Path(text))
    return result


def get_media_root(
    default_root: Path = DEFAULT_MEDIA_ROOT,
    registry_path: Optional[Path] = None,
) -> Path:
    """Return configured GHoSt Reel media_root, falling back to default_root."""
    data = load_suite_registry(registry_path)
    configured = str(data.get("media_root") or "").strip()
    if configured:
        return Path(configured)
    return Path(default_root)


def set_media_root(
    media_root: Path | str,
    registry_path: Optional[Path] = None,
) -> Path:
    """Persist media_root and deduplicated media_dirs while preserving model_dirs."""
    root = Path(media_root)
    data = load_suite_registry(registry_path)
    existing_dirs = data.get("media_dirs")
    media_dirs_list = existing_dirs if isinstance(existing_dirs, list) else []
    merged_dirs = [str(p) for p in _dedupe_paths([root, *media_dirs_list])]
    save_suite_registry(
        {
            "media_root": str(root),
            "media_dirs": merged_dirs,
        },
        registry_path=registry_path,
    )
    return root


def get_all_search_dirs(
    default_root: Path = DEFAULT_MEDIA_ROOT,
    registry_path: Optional[Path] = None,
) -> List[Path]:
    """Return deduplicated search roots: media_root, media_dirs, and model_dirs."""
    data = load_suite_registry(registry_path)
    candidates: List[Path | str] = []
    if data.get("media_root"):
        candidates.append(str(data["media_root"]))
    candidates.append(default_root)
    if isinstance(data.get("media_dirs"), list):
        candidates.extend(data["media_dirs"])
    if isinstance(data.get("model_dirs"), list):
        candidates.extend(data["model_dirs"])
    return _dedupe_paths(candidates)


def _is_os_drive(target_dir: Path) -> bool:
    if os.name != "nt":
        return False
    sys_drive = os.environ.get("SystemDrive", "C:").rstrip("\\/").lower()
    target_drive = os.path.splitdrive(os.path.abspath(str(target_dir)))[0].lower()
    return bool(target_drive and target_drive == sys_drive)


def _existing_anchor_for_disk_usage(target_dir: Path) -> Path:
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return probe


def check_disk_space(
    target_dir: Path,
    missing_bytes: int,
    *,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> Dict[str, Any]:
    """Enforce missing_bytes * 1.15 + OS-drive 15 GiB reserve (2 GiB non-OS)."""
    os_drive = _is_os_drive(target_dir)
    reserve_bytes = OS_DRIVE_RESERVE_BYTES if os_drive else OTHER_DRIVE_RESERVE_BYTES
    buffered_bytes = int(math.ceil(max(0, int(missing_bytes)) * DOWNLOAD_BUFFER_FACTOR))
    needed_total_bytes = buffered_bytes + reserve_bytes

    anchor = _existing_anchor_for_disk_usage(target_dir)
    usage = disk_usage_fn(anchor)
    free_bytes = int(usage.free)

    result = {
        "target_dir": str(target_dir),
        "is_os_drive": os_drive,
        "missing_bytes": int(missing_bytes),
        "buffered_bytes": buffered_bytes,
        "reserve_bytes": reserve_bytes,
        "required_bytes": needed_total_bytes,
        "free_bytes": free_bytes,
        "ok": free_bytes >= needed_total_bytes,
    }
    if not result["ok"]:
        raise DiskSpaceError(
            f"Insufficient free disk space on {target_dir}: "
            f"need {needed_total_bytes / GIB:.2f} GiB "
            f"({missing_bytes / GIB:.2f} GiB * 1.15 + {reserve_bytes / GIB:.0f} GiB reserve), "
            f"only {free_bytes / GIB:.2f} GiB free."
        )
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


class BundleStore:
    """Manages content-addressed artifacts, deduplication, and bundle downloads."""

    def __init__(
        self,
        manifest_path: Optional[Path] = None,
        default_media_root: Optional[Path] = None,
        registry_path: Optional[Path] = None,
    ) -> None:
        self.manifest_path = (
            Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH
        )
        self.default_media_root = (
            Path(default_media_root)
            if default_media_root is not None
            else DEFAULT_MEDIA_ROOT
        )
        self.registry_path = (
            Path(registry_path) if registry_path is not None else SUITE_PATHS_FILE
        )
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.artifacts: Dict[str, Dict[str, Any]] = self.manifest.get("artifacts", {})
        self.bundles: List[Dict[str, Any]] = self.manifest.get("bundles", [])
        self._bundles_by_id: Dict[str, Dict[str, Any]] = {
            str(b["id"]): b for b in self.bundles
        }

    @property
    def media_root(self) -> Path:
        return get_media_root(
            default_root=self.default_media_root,
            registry_path=self.registry_path,
        )

    @property
    def search_dirs(self) -> List[Path]:
        return get_all_search_dirs(
            default_root=self.default_media_root,
            registry_path=self.registry_path,
        )

    def get_artifact(self, artifact_id: str) -> Dict[str, Any]:
        if artifact_id not in self.artifacts:
            raise KeyError(f"Unknown artifact_id: {artifact_id}")
        return self.artifacts[artifact_id]

    def get_bundle(self, bundle_id: str) -> Dict[str, Any]:
        if bundle_id not in self._bundles_by_id:
            raise KeyError(f"Unknown bundle_id: {bundle_id}")
        return self._bundles_by_id[bundle_id]

    def artifact_dest_path(self, artifact_id: str) -> Path:
        art = self.get_artifact(artifact_id)
        return self.media_root / str(art["sdcpp_subdir"]) / str(art["filename"])

    def resolve_artifact(self, artifact_id: str) -> Optional[Path]:
        """Locate an already-downloaded artifact matching expected byte size."""
        art = self.get_artifact(artifact_id)
        expected_size = int(art["size_bytes"])
        subdir = str(art["sdcpp_subdir"])
        filename = str(art["filename"])

        for root in self.search_dirs:
            for candidate in (root / subdir / filename, root / filename):
                if candidate.is_file():
                    try:
                        if candidate.stat().st_size == expected_size:
                            return candidate
                    except OSError:
                        continue
        return None

    def bundle_status(self, bundle_id: str) -> Dict[str, Any]:
        """Compute local installation status, total bytes, and missing artifacts."""
        bundle = self.get_bundle(bundle_id)
        components: Dict[str, str] = bundle.get("components", {})

        total_bytes = 0
        missing_bytes = 0
        resolved: Dict[str, str] = {}
        missing_artifacts: List[str] = []
        seen_artifacts: Set[str] = set()

        for slot, artifact_id in components.items():
            art = self.get_artifact(artifact_id)
            size_b = int(art["size_bytes"])
            if artifact_id not in seen_artifacts:
                seen_artifacts.add(artifact_id)
                total_bytes += size_b
            path = self.resolve_artifact(artifact_id)
            if path is not None:
                resolved[slot] = str(path)
            else:
                if artifact_id not in missing_artifacts:
                    missing_artifacts.append(artifact_id)
                    missing_bytes += size_b

        return {
            "bundle_id": bundle_id,
            "display_name": bundle.get("display_name", bundle_id),
            "installed": len(missing_artifacts) == 0,
            "total_bytes": total_bytes,
            "missing_bytes": missing_bytes,
            "resolved_components": resolved,
            "missing_artifacts": missing_artifacts,
        }

    def installed_bundle_ids(self) -> Set[str]:
        return {
            bid for bid in self._bundles_by_id if self.bundle_status(bid)["installed"]
        }

    def write_bundle_notices(self, bundle_id: str) -> List[Path]:
        """Write LICENSE.txt and NOTICE.txt into <media_root>/bundles/<bundle_id>/."""
        bundle = self.get_bundle(bundle_id)
        policy = bundle.get("license_policy", {})
        if not policy.get("requires_notice_file"):
            return []

        bundle_dir = self.media_root / "bundles" / bundle_id
        written: List[Path] = []
        license_text = str(policy.get("license_text") or "").strip()
        notice_text = str(policy.get("notice_text") or "").strip()
        if license_text:
            lic_path = bundle_dir / "LICENSE.txt"
            _atomic_write_text(lic_path, license_text + "\n")
            written.append(lic_path)
        if notice_text:
            not_path = bundle_dir / "NOTICE.txt"
            _atomic_write_text(not_path, notice_text + "\n")
            written.append(not_path)
        return written

    def download_artifact(
        self,
        artifact_id: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
        timeout: Tuple[int, int] = (20, 120),
        disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
        skip_disk_check: bool = False,
    ) -> Path:
        """Download an artifact via resumable HTTP Range with incremental SHA-256."""
        existing_path = self.resolve_artifact(artifact_id)
        if existing_path is not None:
            return existing_path

        art = self.get_artifact(artifact_id)
        expected_sha = str(art["sha256"]).lower()
        expected_size = int(art["size_bytes"])
        sources = sorted(
            art.get("sources", []),
            key=lambda s: int(s.get("priority", 99)),
        )
        if not sources:
            raise ValueError(f"No download sources configured for {artifact_id}")
        url = str(sources[0]["url"])

        dest = self.artifact_dest_path(artifact_id)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part_path = dest.with_name(f"{dest.name}.part")

        existing_part = part_path.stat().st_size if part_path.is_file() else 0
        if not skip_disk_check:
            remaining = max(0, expected_size - existing_part)
            check_disk_space(dest.parent, remaining, disk_usage_fn=disk_usage_fn)

        def _compute_part_hash_and_size() -> Tuple[hashlib._Hash, int]:
            hasher = hashlib.sha256()
            size = 0
            if part_path.is_file():
                with part_path.open("rb") as fh:
                    while True:
                        chunk = fh.read(DOWNLOAD_CHUNK_SIZE)
                        if not chunk:
                            break
                        hasher.update(chunk)
                        size += len(chunk)
            return hasher, size

        def _stream_into(
            resp: requests.Response,
            hasher: hashlib._Hash,
            offset: int,
        ) -> None:
            resp.raise_for_status()
            if resp.status_code == 200 and offset > 0:
                offset = 0
                hasher = hashlib.sha256()
            mode = "ab" if offset > 0 else "wb"
            downloaded = offset
            with part_path.open(mode) as out_f:
                for chunk in resp.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Download cancelled by user.")
                    if not chunk:
                        continue
                    out_f.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(artifact_id, downloaded, expected_size)

            actual_sha = hasher.hexdigest().lower()
            if actual_sha != expected_sha:
                part_path.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {artifact_id} ({dest.name}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )

        hasher, resume_offset = _compute_part_hash_and_size()
        headers = {"User-Agent": "GHostReeL/0.1.0"}
        if resume_offset > 0:
            headers["Range"] = f"bytes={resume_offset}-"

        with requests.get(
            url, headers=headers, stream=True, timeout=timeout, allow_redirects=True
        ) as resp:
            if resp.status_code == 416 and resume_offset > 0:
                part_path.unlink(missing_ok=True)
                with requests.get(
                    url,
                    headers={"User-Agent": "GHostReeL/0.1.0"},
                    stream=True,
                    timeout=timeout,
                    allow_redirects=True,
                ) as fresh:
                    _stream_into(fresh, hashlib.sha256(), 0)
            else:
                _stream_into(resp, hasher, resume_offset)

        os.replace(part_path, dest)
        return dest

    def download_bundle(
        self,
        bundle_id: str,
        *,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
        disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
    ) -> Dict[str, Any]:
        """Download all missing artifacts for a bundle, skipping shared duplicates."""
        status = self.bundle_status(bundle_id)
        if status["missing_bytes"] > 0:
            check_disk_space(
                self.media_root,
                status["missing_bytes"],
                disk_usage_fn=disk_usage_fn,
            )

        downloaded: List[str] = []
        for artifact_id in status["missing_artifacts"]:
            self.download_artifact(
                artifact_id,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                disk_usage_fn=disk_usage_fn,
                skip_disk_check=True,
            )
            downloaded.append(artifact_id)

        notices = [str(p) for p in self.write_bundle_notices(bundle_id)]
        final_status = self.bundle_status(bundle_id)
        final_status["downloaded_artifacts"] = downloaded
        final_status["notice_files"] = notices
        return final_status
