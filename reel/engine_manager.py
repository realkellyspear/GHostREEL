# SPDX-License-Identifier: MIT
"""Pinned stable-diffusion.cpp engine manager with SHA-256 checks and A/B swaps."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import zipfile

import requests

from reel.job_object import WindowsJobObject
from reel import paths as reel_paths

DOWNLOAD_CHUNK_SIZE = 512 * 1024
SLOTS = ("slot_a", "slot_b")


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _find_sd_server_exe(slot_dir: Path) -> Path:
    exe_name = "sd-server.exe" if os.name == "nt" else "sd-server"
    for candidate in sorted(slot_dir.rglob(exe_name)):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate {exe_name} inside {slot_dir}")


def _download_with_resume(
    url: str,
    dest_path: Path,
    expected_sha256: str,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Path:
    """Download an archive to a .part file with HTTP Range resume and SHA-256 verify."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and _sha256_file(dest_path) == expected_sha256.lower():
        return dest_path

    part_path = dest_path.with_name(f"{dest_path.name}.part")
    existing = part_path.stat().st_size if part_path.is_file() else 0
    headers = {"User-Agent": "GHostReeL/0.1.0"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    def _stream(resp: requests.Response, offset: int) -> None:
        resp.raise_for_status()
        if resp.status_code == 200 and offset > 0:
            offset = 0
        content_len = int(resp.headers.get("Content-Length") or 0)
        total = (offset + content_len) if content_len > 0 else 0
        downloaded = offset
        mode = "ab" if offset > 0 else "wb"
        with part_path.open(mode) as out_f:
            for chunk in resp.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                if not chunk:
                    continue
                out_f.write(chunk)
                downloaded += len(chunk)
                if progress_cb is not None:
                    progress_cb(downloaded, total)

    with requests.get(url, headers=headers, stream=True, timeout=(20, 120), allow_redirects=True) as resp:
        if resp.status_code == 416 and existing > 0:
            part_path.unlink(missing_ok=True)
            with requests.get(
                url,
                headers={"User-Agent": "GHostReeL/0.1.0"},
                stream=True,
                timeout=(20, 120),
                allow_redirects=True,
            ) as fresh:
                _stream(fresh, 0)
        else:
            _stream(resp, existing)

    actual = _sha256_file(part_path)
    expected = expected_sha256.lower()
    if actual != expected:
        part_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {dest_path.name}: expected {expected}, got {actual}"
        )

    os.replace(part_path, dest_path)
    return dest_path


class EngineManager:
    """Downloads, verifies, probes, and atomically swaps pinned sd-server builds."""

    def __init__(
        self,
        root_dir: Optional[Path] = None,
        manifest_path: Optional[Path] = None,
        install_dir: Optional[Path] = None,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else reel_paths.get_data_dir()
        self.install_dir = (
            Path(install_dir) if install_dir is not None else reel_paths.get_install_dir()
        )
        self.manifest_path = (
            Path(manifest_path)
            if manifest_path is not None
            else reel_paths.resolve_resource("catalog/engine_manifest.json")
        )
        self.engines_dir = self.root_dir / "engines"
        self.cache_dir = self.engines_dir / "_cache"
        self.active_file = self.engines_dir / "active_engine.json"
        self.manifest = self._load_manifest()

    def _load_manifest(self) -> Dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    @property
    def pinned_tag(self) -> str:
        return str(self.manifest["pinned_tag"])

    def get_active_state(self) -> Dict[str, Any]:
        if not self.active_file.is_file():
            return {}
        try:
            data = json.loads(self.active_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _choose_inactive_slot(self, backend: str) -> str:
        state = self.get_active_state()
        backend_state = state.get("backends", {}).get(backend, {})
        current_slot = backend_state.get("slot")
        return "slot_b" if current_slot == "slot_a" else "slot_a"

    def _get_active_exe(self, backend: str) -> Optional[Path]:
        # 1. Check writable user-managed A/B slot first.
        state = self.get_active_state()
        backend_state = state.get("backends", {}).get(backend)
        if isinstance(backend_state, dict) and backend_state.get("tag") == self.pinned_tag:
            exe_str = backend_state.get("exe_path")
            if exe_str:
                exe_path = Path(exe_str)
                if exe_path.is_file():
                    return exe_path

        # 2. Fall back to read-only bundled engine beside the installed executable.
        exe_name = "sd-server.exe" if os.name == "nt" else "sd-server"
        bundled_root = self.install_dir / "engines" / backend
        for candidate in (
            bundled_root / exe_name,
            bundled_root / "slot_a" / exe_name,
            bundled_root / "slot_b" / exe_name,
        ):
            if candidate.is_file():
                return candidate
        return None

    def _extract_archives_to_slot(self, archives: List[Path], slot_dir: Path) -> Path:
        if slot_dir.exists():
            shutil.rmtree(slot_dir)
        slot_dir.mkdir(parents=True, exist_ok=True)
        for archive_path in archives:
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(slot_dir)
        return _find_sd_server_exe(slot_dir)

    def _promote_slot(self, backend: str, slot: str, exe_path: Path) -> None:
        state = self.get_active_state()
        backends_map = state.setdefault("backends", {})
        backends_map[backend] = {
            "slot": slot,
            "tag": self.pinned_tag,
            "exe_path": str(exe_path),
            "promoted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        state["default_backend"] = backend
        _atomic_write_json(self.active_file, state)

    def probe_executable(
        self,
        exe_path: Path,
        model_dirs: Optional[List[Path]] = None,
        extra_env: Optional[Dict[str, str]] = None,
        timeout_sec: float = 20.0,
    ) -> Dict[str, Any]:
        """Launch sd-server inside a WindowsJobObject and verify /sdcpp/v1/capabilities."""
        port = _find_free_loopback_port()
        tmp_model_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        if model_dirs:
            dirs_to_use = [str(Path(d)) for d in model_dirs]
        else:
            tmp_model_dir = tempfile.TemporaryDirectory(prefix="ghost_reel_models_")
            dirs_to_use = [tmp_model_dir.name]

        cmd: List[str] = [
            str(exe_path),
            "--listen-ip",
            "127.0.0.1",
            "--listen-port",
            str(port),
        ]
        for model_dir in dirs_to_use:
            cmd.extend(["--model-dir", model_dir])

        env = os.environ.copy()
        if extra_env:
            env.update({k: str(v) for k, v in extra_env.items()})

        stderr_lines: List[str] = []
        stdout_lines: List[str] = []

        def _drain(stream: Any, target: List[str]) -> None:
            try:
                for line in iter(stream.readline, b""):
                    decoded = line.decode("utf-8", errors="replace").rstrip()
                    if decoded:
                        target.append(decoded)
                        if len(target) > 60:
                            del target[0]
            except Exception:
                pass

        t0 = time.perf_counter()
        url = f"http://127.0.0.1:{port}/sdcpp/v1/capabilities"
        try:
            with WindowsJobObject() as job:
                proc = job.spawn(
                    cmd,
                    cwd=str(exe_path.parent),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                if proc.stderr is not None:
                    threading.Thread(
                        target=_drain, args=(proc.stderr, stderr_lines), daemon=True
                    ).start()
                if proc.stdout is not None:
                    threading.Thread(
                        target=_drain, args=(proc.stdout, stdout_lines), daemon=True
                    ).start()

                deadline = time.monotonic() + timeout_sec
                last_error = ""
                while time.monotonic() < deadline:
                    rc = proc.poll()
                    if rc is not None:
                        time.sleep(0.1)
                        detail = "\n".join(stderr_lines[-15:] or stdout_lines[-15:])
                        raise RuntimeError(
                            f"sd-server exited prematurely with code {rc}.\n{detail}"
                        )
                    try:
                        resp = requests.get(url, timeout=1.5)
                        if resp.status_code == 200:
                            payload = resp.json()
                            probe_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                            return {
                                "endpoint": url,
                                "http_status": resp.status_code,
                                "probe_ms": probe_ms,
                                "capabilities": payload,
                            }
                        last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    except Exception as exc:
                        last_error = str(exc)
                    time.sleep(0.2)

                detail = "\n".join(stderr_lines[-15:] or stdout_lines[-15:])
                raise TimeoutError(
                    f"Timed out waiting for sd-server health check at {url}. "
                    f"Last error: {last_error}\n{detail}"
                )
        finally:
            if tmp_model_dir is not None:
                tmp_model_dir.cleanup()

    def ensure_engine(
        self,
        backend: str = "vulkan",
        *,
        force_reinstall: bool = False,
        progress_cb: Optional[Callable[[str, int, int], None]] = None,
    ) -> Path:
        """Ensure pinned backend is installed, probed, and atomically promoted."""
        backends = self.manifest.get("backends", {})
        if backend not in backends:
            raise ValueError(f"Unknown backend '{backend}'. Valid: {sorted(backends)}")

        if not force_reinstall:
            active_exe = self._get_active_exe(backend)
            if active_exe is not None:
                return active_exe

        spec = backends[backend]
        downloaded_archives: List[Path] = []
        for archive in spec["archives"]:
            filename = str(archive["filename"])
            dest = self.cache_dir / self.pinned_tag / filename
            cb = (
                (lambda done, total, fn=filename: progress_cb(fn, done, total))
                if progress_cb is not None
                else None
            )
            _download_with_resume(
                url=str(archive["url"]),
                dest_path=dest,
                expected_sha256=str(archive["sha256"]),
                progress_cb=cb,
            )
            downloaded_archives.append(dest)

        inactive_slot = self._choose_inactive_slot(backend)
        slot_dir = self.engines_dir / backend / inactive_slot
        exe_path = self._extract_archives_to_slot(downloaded_archives, slot_dir)

        # Atomic A/B promotion: only switch active_engine.json after probe passes.
        self.probe_executable(exe_path)
        self._promote_slot(backend, inactive_slot, exe_path)
        return exe_path

    def health_check(self, backend: str = "vulkan") -> Dict[str, Any]:
        """Ensure pinned engine is ready and return full live health-check result."""
        exe_path = self.ensure_engine(backend=backend)
        probe = self.probe_executable(exe_path)
        return {
            "backend": backend,
            "tag": self.pinned_tag,
            "exe_path": str(exe_path),
            "http_status": probe["http_status"],
            "endpoint": probe["endpoint"],
            "probe_ms": probe["probe_ms"],
            "capabilities": probe["capabilities"],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="GHostReeL sd-server engine manager")
    parser.add_argument("--backend", default="vulkan", help="Backend pack (vulkan, cuda12, rocm10, cpu)")
    parser.add_argument("--smoke-test", action="store_true", help="Ensure engine and run live health check")
    args = parser.parse_args()

    manager = EngineManager()
    if args.smoke_test:
        def _log_progress(filename: str, done: int, total: int) -> None:
            if total > 0 and (done == total or done % (4 * 1024 * 1024) < DOWNLOAD_CHUNK_SIZE):
                pct = done / total * 100.0
                print(
                    f"[download] {filename}: {done / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB ({pct:.1f}%)",
                    file=sys.stderr,
                )

        manager.ensure_engine(backend=args.backend, progress_cb=_log_progress)
        result = manager.health_check(backend=args.backend)
        print(json.dumps(result, indent=2))
        return 0

    print(json.dumps({"pinned_tag": manager.pinned_tag, "active": manager.get_active_state()}, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main())
