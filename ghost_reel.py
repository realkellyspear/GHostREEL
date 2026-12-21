#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GHoSt Reel — Loopback FastAPI control plane & PyWebView desktop shell.

Strictly binds to 127.0.0.1 (port range 5575+) and never binds to 0.0.0.0.
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import inspect
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional
import urllib.parse
import uuid
import webbrowser

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from reel import __version__
from reel.backend_adapter import (
    GenerationCancelled,
    GenerationError,
    GenerationProgress,
    GenerationRequest,
    SdServerAdapter,
)
from reel.bundle_store import (
    SUITE_PATHS_FILE,
    BundleStore,
    DiskSpaceError,
    GIB,
    load_suite_registry,
    set_media_root,
)
from reel.check_fit import estimate_check_fit, filter_catalog_for_hardware
from reel.engine_manager import EngineManager
from reel.hardware import probe_hardware
from reel import paths as reel_paths
from reel.remuxer import VideoRemuxer

IS_FROZEN = reel_paths.is_frozen()
APP_DIR = reel_paths.get_data_dir()
INSTALL_DIR = reel_paths.get_install_dir()
RESOURCE_DIR = reel_paths.get_resource_dir()
LOOPBACK_HOST = "127.0.0.1"
DEFAULT_PORT = 5575
ALLOWED_EXTERNAL_URLS = frozenset(
    {
        "https://github.com/realkellyspear/GHostREEL",
        "https://www.wildemindpress.com",
        "mailto:info@wildemindpress.com",
    }
)


def open_external_url(url: str) -> str:
    """Validate and open an allowlisted https/mailto URL in the system default app."""
    cleaned = str(url or "").strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() not in {"https", "mailto"} or cleaned not in ALLOWED_EXTERNAL_URLS:
        raise ValueError(f"Blocked non-allowlisted URL: {cleaned}")
    webbrowser.open(cleaned)
    return cleaned


def _find_available_port(preferred: int = DEFAULT_PORT) -> int:
    env_port = os.environ.get("GHOST_REEL_PORT")
    if env_port:
        return int(env_port)
    for candidate in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.15)
            if probe.connect_ex((LOOPBACK_HOST, candidate)) == 0:
                continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((LOOPBACK_HOST, candidate))
                return candidate
            except OSError:
                continue
    return preferred


def _default_media_root(app_dir: Path, registry_path: Path) -> Path:
    reg = load_suite_registry(registry_path)
    if reg.get("media_root"):
        return Path(str(reg["media_root"]))

    if sys.platform == "win32":
        try:
            sys_drive = os.environ.get("SystemDrive", "C:").rstrip("\\/")
            c_free = shutil.disk_usage(f"{sys_drive}\\").free
            if c_free < 60 * GIB:
                best_drive: Optional[str] = None
                best_free = c_free
                for letter in "DEFGHIJKLMNOPQRSTUVWXYZ":
                    root = Path(f"{letter}:\\")
                    if root.exists():
                        try:
                            free = shutil.disk_usage(root).free
                            if free > best_free:
                                best_free = free
                                best_drive = f"{letter}:"
                        except OSError:
                            continue
                if best_drive is not None:
                    return Path(f"{best_drive}\\GHoStReelModels")
        except Exception:
            pass
    return app_dir / "models"


def _load_settings(path: Path) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "theme": "dark",
        "active_backend": "vulkan",
        "idle_timeout_sec": 300,
        "output_dir": "",
    }
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                defaults.update(data)
    except Exception:
        pass
    if defaults.get("theme") not in {"dark", "light"}:
        defaults["theme"] = "dark"
    if defaults.get("active_backend") not in {"vulkan", "cuda12", "rocm10", "cpu"}:
        defaults["active_backend"] = "vulkan"
    return defaults


def _save_settings(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _safe_child(root: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    root_resolved = root.resolve()
    candidate = (root_resolved / filename).resolve()
    if candidate.parent != root_resolved:
        raise HTTPException(status_code=400, detail="Invalid path.")
    return candidate


class SettingsUpdate(BaseModel):
    theme: Optional[str] = None
    active_backend: Optional[str] = None
    media_root: Optional[str] = None
    output_dir: Optional[str] = None
    idle_timeout_sec: Optional[float] = Field(default=None, ge=0.0, le=86400.0)


class EngineInstallRequest(BaseModel):
    backend: str = "vulkan"


class ExternalLinkRequest(BaseModel):
    url: str


class GenerateBody(BaseModel):
    bundle_id: str
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = ""
    width: Optional[int] = Field(default=None, ge=64, le=4096)
    height: Optional[int] = Field(default=None, ge=64, le=4096)
    steps: Optional[int] = Field(default=None, ge=1, le=200)
    cfg_scale: Optional[float] = Field(default=None, ge=0.0, le=30.0)
    sampling_method: Optional[str] = None
    seed: int = -1
    video_frames: Optional[int] = Field(default=None, ge=1, le=513)
    fps: Optional[int] = Field(default=None, ge=1, le=60)
    init_image_b64: Optional[str] = None


class ReelRuntime:
    """Owns control-plane state, downloads, jobs, and SdServerAdapter lifecycle."""

    def __init__(
        self,
        *,
        app_dir: Optional[Path] = None,
        resource_dir: Optional[Path] = None,
        install_dir: Optional[Path] = None,
        registry_path: Path = SUITE_PATHS_FILE,
        output_dir: Optional[Path] = None,
        port: int = DEFAULT_PORT,
        manifest_path: Optional[Path] = None,
    ) -> None:
        self.app_dir = Path(app_dir) if app_dir is not None else reel_paths.get_data_dir()
        self.resource_dir = (
            Path(resource_dir) if resource_dir is not None else reel_paths.get_resource_dir()
        )
        self.install_dir = (
            Path(install_dir) if install_dir is not None else reel_paths.get_install_dir()
        )
        self.registry_path = Path(registry_path)
        self.port = int(port)
        self.app_dir.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.app_dir / "ghost_reel_settings.json"
        self.logs_dir = self.app_dir / "logs"
        self.assets_dir = (
            self.resource_dir / "assets"
            if (self.resource_dir / "assets").is_dir()
            else self.install_dir / "assets"
        )
        self.html_path = (
            self.resource_dir / "ghost_reel.html"
            if (self.resource_dir / "ghost_reel.html").is_file()
            else self.install_dir / "ghost_reel.html"
        )
        self.settings = _load_settings(self.settings_path)
        configured_output = str(self.settings.get("output_dir") or "").strip()
        if output_dir is not None:
            self.output_dir = Path(output_dir)
        elif configured_output:
            self.output_dir = Path(configured_output)
        else:
            self.output_dir = self.app_dir / "outputs"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._window: Any = None

        resolved_manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else (
                self.resource_dir / "catalog" / "bundles.json"
                if (self.resource_dir / "catalog" / "bundles.json").is_file()
                else self.install_dir / "catalog" / "bundles.json"
            )
        )
        resolved_engine_manifest = (
            self.resource_dir / "catalog" / "engine_manifest.json"
            if (self.resource_dir / "catalog" / "engine_manifest.json").is_file()
            else self.install_dir / "catalog" / "engine_manifest.json"
        )

        self.engine_manager = EngineManager(
            root_dir=self.app_dir,
            manifest_path=resolved_engine_manifest,
            install_dir=self.install_dir,
        )
        default_media = _default_media_root(self.app_dir, self.registry_path)
        self.bundle_store = BundleStore(
            manifest_path=resolved_manifest,
            default_media_root=default_media,
            registry_path=self.registry_path,
        )
        self.remuxer = VideoRemuxer(root_dir=self.app_dir)
        self.adapter = SdServerAdapter(
            engine_manager=self.engine_manager,
            bundle_store=self.bundle_store,
            remuxer=self.remuxer,
            output_dir=self.output_dir,
            active_backend=str(self.settings.get("active_backend", "vulkan")),
            idle_timeout_sec=float(self.settings.get("idle_timeout_sec", 300)),
        )

        self._lock = threading.RLock()
        self._dl_cancel = threading.Event()
        self._dl_state: Dict[str, Any] = {
            "running": False,
            "bundle_id": None,
            "artifact_id": None,
            "done_bytes": 0,
            "total_bytes": 0,
            "progress_pct": 0.0,
            "status": "idle",
            "error": None,
        }
        self._eng_state: Dict[str, Any] = {
            "running": False,
            "backend": None,
            "filename": None,
            "done_bytes": 0,
            "total_bytes": 0,
            "progress_pct": 0.0,
            "status": "idle",
            "error": None,
        }
        self._job_cancel = threading.Event()
        self._jobs_by_id: Dict[str, Dict[str, Any]] = {}
        self._job_state: Dict[str, Any] = {
            "job_id": None,
            "bundle_id": None,
            "status": "idle",
            "rung": 0,
            "rung_name": "",
            "stage": "",
            "step": 0,
            "total_steps": 0,
            "progress_pct": 0.0,
            "message": "",
            "toast": None,
            "result": None,
            "error": None,
            "updated_at": time.time(),
        }

    def snapshot_download(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._dl_state)

    def snapshot_engine(self) -> Dict[str, Any]:
        with self._lock:
            data = dict(self._eng_state)
        data["active"] = self.engine_manager.get_active_state()
        data["pinned_tag"] = self.engine_manager.pinned_tag
        return data

    def _record_job_snapshot(self, job_id: str, snapshot: Dict[str, Any]) -> None:
        self._jobs_by_id[job_id] = dict(snapshot)
        while len(self._jobs_by_id) > 32:
            oldest_key = next(iter(self._jobs_by_id))
            del self._jobs_by_id[oldest_key]

    def snapshot_job(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._job_state)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._job_state.get("job_id") == job_id:
                return dict(self._job_state)
            stored = self._jobs_by_id.get(job_id)
            return dict(stored) if stored is not None else None

    def set_output_dir(self, new_dir: Path) -> Path:
        target = Path(new_dir).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self.output_dir = target
            self.adapter.output_dir = target
            self.settings["output_dir"] = str(target)
            _save_settings(self.settings_path, self.settings)
        return target

    def open_output_dir(self) -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(str(self.output_dir))
        return self.output_dir

    def set_backend(self, backend: str) -> None:
        self.adapter.unload()
        self.settings["active_backend"] = backend
        _save_settings(self.settings_path, self.settings)
        self.adapter = SdServerAdapter(
            engine_manager=self.engine_manager,
            bundle_store=self.bundle_store,
            remuxer=self.remuxer,
            output_dir=self.output_dir,
            active_backend=backend,
            idle_timeout_sec=float(self.settings.get("idle_timeout_sec", 300)),
        )

    def start_bundle_download(self, bundle_id: str) -> Dict[str, Any]:
        bundle = self.bundle_store.get_bundle(bundle_id)
        with self._lock:
            if self._dl_state["running"]:
                raise HTTPException(status_code=409, detail="Another download is already running.")
            self._dl_cancel = threading.Event()
            cancel_evt = self._dl_cancel
            self._dl_state = {
                "running": True,
                "bundle_id": bundle_id,
                "artifact_id": None,
                "done_bytes": 0,
                "total_bytes": self.bundle_store.bundle_status(bundle_id)["missing_bytes"],
                "progress_pct": 0.0,
                "status": "starting",
                "error": None,
            }

        # Persist media_root on first download so user picks a non-C: drive cleanly.
        if not load_suite_registry(self.registry_path).get("media_root"):
            set_media_root(self.bundle_store.media_root, registry_path=self.registry_path)

        def _worker() -> None:
            try:
                def _on_prog(art_id: str, done: int, total: int) -> None:
                    pct = round((done / total * 100.0), 1) if total > 0 else 0.0
                    with self._lock:
                        self._dl_state.update(
                            {
                                "artifact_id": art_id,
                                "done_bytes": done,
                                "total_bytes": total,
                                "progress_pct": pct,
                                "status": "downloading",
                            }
                        )

                self.bundle_store.download_bundle(
                    bundle_id,
                    cancel_event=cancel_evt,
                    progress_cb=_on_prog,
                )
                with self._lock:
                    self._dl_state.update(
                        {
                            "running": False,
                            "progress_pct": 100.0,
                            "status": "completed",
                            "error": None,
                        }
                    )
            except DiskSpaceError as exc:
                with self._lock:
                    self._dl_state.update(
                        {"running": False, "status": "error", "error": str(exc)}
                    )
            except Exception as exc:
                status = "cancelled" if cancel_evt.is_set() else "error"
                with self._lock:
                    self._dl_state.update(
                        {"running": False, "status": status, "error": str(exc)}
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return {"bundle_id": bundle_id, "display_name": bundle.get("display_name"), "status": "starting"}

    def start_engine_install(self, backend: str) -> Dict[str, Any]:
        if backend not in self.engine_manager.manifest.get("backends", {}):
            raise HTTPException(status_code=400, detail=f"Unknown backend '{backend}'.")
        with self._lock:
            if self._eng_state["running"]:
                raise HTTPException(status_code=409, detail="Engine install already in progress.")
            self._eng_state = {
                "running": True,
                "backend": backend,
                "filename": None,
                "done_bytes": 0,
                "total_bytes": 0,
                "progress_pct": 0.0,
                "status": "downloading",
                "error": None,
            }

        def _worker() -> None:
            try:
                def _on_prog(fn: str, done: int, total: int) -> None:
                    pct = round((done / total * 100.0), 1) if total > 0 else 0.0
                    with self._lock:
                        self._eng_state.update(
                            {
                                "filename": fn,
                                "done_bytes": done,
                                "total_bytes": total,
                                "progress_pct": pct,
                                "status": "downloading",
                            }
                        )

                self.engine_manager.ensure_engine(backend=backend, progress_cb=_on_prog)
                with self._lock:
                    self._eng_state.update(
                        {"running": False, "progress_pct": 100.0, "status": "completed", "error": None}
                    )
            except Exception as exc:
                with self._lock:
                    self._eng_state.update(
                        {"running": False, "status": "error", "error": str(exc)}
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return {"backend": backend, "status": "downloading"}

    def start_generation(self, body: GenerateBody) -> Dict[str, Any]:
        try:
            self.bundle_store.get_bundle(body.bundle_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        status = self.bundle_store.bundle_status(body.bundle_id)
        if not status["installed"]:
            raise HTTPException(
                status_code=409,
                detail=f"Bundle '{body.bundle_id}' is not downloaded yet.",
            )

        local_job_id = f"reel_{uuid.uuid4().hex[:10]}"
        with self._lock:
            if self._job_state["status"] in {"queued", "running", "starting", "generating", "finalizing"}:
                raise HTTPException(status_code=409, detail="A generation job is already active.")
            self._job_cancel = threading.Event()
            cancel_evt = self._job_cancel
            self._job_state = {
                "job_id": local_job_id,
                "bundle_id": body.bundle_id,
                "status": "starting",
                "rung": 0,
                "rung_name": "",
                "stage": "preparing",
                "step": 0,
                "total_steps": 0,
                "progress_pct": 0.0,
                "message": "Checking hardware fit...",
                "toast": None,
                "result": None,
                "error": None,
                "updated_at": time.time(),
            }
            self._record_job_snapshot(local_job_id, self._job_state)

        def _worker() -> None:
            tmp_ref: Optional[Path] = None
            try:
                if body.init_image_b64:
                    raw_b64 = body.init_image_b64
                    if "," in raw_b64:
                        raw_b64 = raw_b64.split(",", 1)[1]
                    img_bytes = base64.b64decode(raw_b64)
                    fd, tmp_name = tempfile.mkstemp(prefix="ghostreel_ref_", suffix=".png")
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(img_bytes)
                    tmp_ref = Path(tmp_name)

                req = GenerationRequest(
                    bundle_id=body.bundle_id,
                    prompt=body.prompt.strip(),
                    negative_prompt=body.negative_prompt.strip(),
                    width=body.width,
                    height=body.height,
                    steps=body.steps,
                    cfg_scale=body.cfg_scale,
                    sampling_method=body.sampling_method,
                    seed=body.seed,
                    video_frames=body.video_frames,
                    fps=body.fps,
                    init_image_path=tmp_ref,
                )

                def _on_progress(prog: GenerationProgress) -> None:
                    raw_status = (prog.status or "running").lower()
                    # Never publish terminal status before output is written and result_payload is attached.
                    if raw_status in {"completed", "failed", "cancelled"}:
                        mapped_status = "finalizing"
                        mapped_stage = "saving" if raw_status == "completed" else (prog.stage or "finalizing")
                        mapped_pct = (
                            min(99.0, max(float(prog.progress_pct), 95.0))
                            if raw_status == "completed"
                            else float(prog.progress_pct)
                        )
                    else:
                        mapped_status = raw_status
                        mapped_stage = prog.stage
                        mapped_pct = float(prog.progress_pct)

                    with self._lock:
                        self._job_state.update(
                            {
                                "status": mapped_status,
                                "rung": prog.rung,
                                "rung_name": prog.rung_name,
                                "stage": mapped_stage,
                                "step": prog.step,
                                "total_steps": prog.total_steps,
                                "progress_pct": mapped_pct,
                                "message": prog.message,
                                "updated_at": time.time(),
                            }
                        )
                        self._record_job_snapshot(local_job_id, self._job_state)

                result = self.adapter.generate(
                    req,
                    progress_cb=_on_progress,
                    cancel_event=cancel_evt,
                )
                result_payload = {
                    "job_id": result.job_id,
                    "bundle_id": result.bundle_id,
                    "modality": result.modality,
                    "filename": result.output_path.name,
                    "url": f"/outputs/{result.output_path.name}",
                    "rung_used": result.rung_used,
                    "rung_name": result.rung_name,
                    "width": result.width,
                    "height": result.height,
                    "video_frames": result.video_frames,
                    "elapsed_sec": result.elapsed_sec,
                    "seed": result.seed,
                    "encoder_used": result.encoder_used,
                    "fallback_used": result.fallback_used,
                }
                with self._lock:
                    self._job_state.update(
                        {
                            "status": "completed",
                            "stage": "done",
                            "progress_pct": 100.0,
                            "rung": result.rung_used,
                            "rung_name": result.rung_name,
                            "toast": result.toast,
                            "result": result_payload,
                            "error": None,
                            "updated_at": time.time(),
                        }
                    )
                    self._record_job_snapshot(local_job_id, self._job_state)
            except GenerationCancelled as exc:
                with self._lock:
                    self._job_state.update(
                        {
                            "status": "cancelled",
                            "stage": "cancelled",
                            "error": str(exc),
                            "updated_at": time.time(),
                        }
                    )
                    self._record_job_snapshot(local_job_id, self._job_state)
            except (GenerationError, Exception) as exc:
                with self._lock:
                    self._job_state.update(
                        {
                            "status": "failed",
                            "stage": "failed",
                            "error": str(exc),
                            "updated_at": time.time(),
                        }
                    )
                    self._record_job_snapshot(local_job_id, self._job_state)
            finally:
                if tmp_ref is not None:
                    tmp_ref.unlink(missing_ok=True)

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": local_job_id, "status": "starting"}

    def shutdown(self) -> None:
        self._dl_cancel.set()
        self._job_cancel.set()
        self.adapter.shutdown()


def _enable_webview2_context_menu() -> None:
    """Keep WebView2's native right-click Cut/Copy/Paste/Select All menu enabled."""
    try:
        from webview.platforms import edgechromium
    except Exception:
        return
    edge_cls = getattr(edgechromium, "EdgeChrome", None)
    if edge_cls is None or getattr(edge_cls, "_ghostreel_ctx_menu_patched", False):
        return
    orig_ready = getattr(edge_cls, "on_webview_ready", None)
    if orig_ready is None:
        return

    def _patched_on_webview_ready(self: Any, sender: Any, args: Any) -> Any:
        result = orig_ready(self, sender, args)
        try:
            if getattr(args, "IsSuccess", False):
                wv_settings = sender.CoreWebView2.Settings
                wv_settings.AreDefaultContextMenusEnabled = True
                wv_settings.AreDevToolsEnabled = False
        except Exception:
            pass
        return result

    edge_cls.on_webview_ready = _patched_on_webview_ready
    edge_cls._ghostreel_ctx_menu_patched = True


def pick_output_folder_from_window(rt: ReelRuntime, window: Any) -> Dict[str, Any]:
    """Open the native folder dialog and persist the chosen output folder."""
    import webview

    file_dialog_enum = getattr(webview, "FileDialog", None)
    dialog_type = getattr(file_dialog_enum, "FOLDER", None)
    if dialog_type is None:
        dialog_type = getattr(webview, "FOLDER_DIALOG", 20)

    chosen = window.create_file_dialog(dialog_type, directory=str(rt.output_dir))
    selected = ""
    if isinstance(chosen, (tuple, list)):
        selected = str(chosen[0]).strip() if chosen else ""
    elif isinstance(chosen, str):
        selected = chosen.strip()

    if selected:
        updated = rt.set_output_dir(Path(selected))
        return {"selected": True, "output_dir": str(updated)}
    return {"selected": False, "output_dir": str(rt.output_dir)}


class ReelDesktopApi:
    """pywebview JS API bridge for native Windows dialogs."""

    def __init__(self, runtime: ReelRuntime) -> None:
        self._runtime = runtime

    def pick_output_folder(self) -> Dict[str, Any]:
        window = self._runtime._window
        if window is None:
            return {"selected": False, "headless": True, "output_dir": str(self._runtime.output_dir)}
        return pick_output_folder_from_window(self._runtime, window)

    def open_output_folder(self) -> Dict[str, Any]:
        opened = self._runtime.open_output_dir()
        return {"opened": True, "output_dir": str(opened)}

    def open_external(self, url: str) -> Dict[str, Any]:
        opened = open_external_url(url)
        return {"opened": True, "url": opened}


def create_app(runtime: Optional[ReelRuntime] = None) -> FastAPI:
    rt = runtime if runtime is not None else ReelRuntime()
    app = FastAPI(title="GHostREEL", version=__version__)
    app.state.runtime = rt

    @app.get("/")
    def index() -> FileResponse:
        if not rt.html_path.is_file():
            raise HTTPException(status_code=500, detail="UI file ghost_reel.html not found.")
        return FileResponse(rt.html_path, media_type="text/html")

    @app.get("/assets/{filename}")
    def get_asset(filename: str) -> FileResponse:
        target = _safe_child(rt.assets_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Asset not found.")
        return FileResponse(target)

    @app.get("/outputs/{filename}")
    def get_output(filename: str) -> FileResponse:
        target = _safe_child(rt.output_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Output not found.")
        return FileResponse(target)

    @app.get("/v1/status")
    def v1_status() -> Dict[str, Any]:
        status = rt.adapter.status()
        status["version"] = __version__
        status["port"] = rt.port
        return status

    @app.post("/v1/unload")
    def v1_unload() -> Dict[str, Any]:
        rt.adapter.unload()
        return {"status": "unloaded"}

    @app.post("/internal/release-vram")
    def internal_release_vram() -> Dict[str, Any]:
        rt.adapter.unload()
        return {"status": "released"}

    @app.get("/api/info")
    def api_info() -> Dict[str, Any]:
        return {
            "name": "GHostREEL",
            "tagline": "GPU HOST to RENDER EVERYTHING EXPLICITLY LOCALLY",
            "version": __version__,
            "engine": "sd-server",
            "active_backend": str(rt.settings.get("active_backend", "vulkan")),
            "pinned_tag": rt.engine_manager.pinned_tag,
            "license_summary": "MIT License · Powered by stable-diffusion.cpp (MIT) and LGPL FFmpeg (no GPL encoders).",
            "links": {
                "github": "https://github.com/realkellyspear/GHostREEL",
                "website": "https://www.wildemindpress.com",
                "email": "info@wildemindpress.com",
                "mailto": "mailto:info@wildemindpress.com",
            },
        }

    @app.post("/api/open-external")
    def api_open_external(body: ExternalLinkRequest) -> Dict[str, Any]:
        try:
            opened = open_external_url(body.url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"opened": True, "url": opened}

    @app.get("/api/hardware")
    def api_hardware() -> Dict[str, Any]:
        backend = str(rt.settings.get("active_backend", "vulkan"))
        hw = probe_hardware(active_backend=backend)
        media_root = rt.bundle_store.media_root
        probe_anchor = media_root
        while not probe_anchor.exists() and probe_anchor.parent != probe_anchor:
            probe_anchor = probe_anchor.parent
        free_gib = 0.0
        try:
            free_gib = round(shutil.disk_usage(probe_anchor).free / GIB, 2)
        except Exception:
            pass
        return {
            **hw,
            "media_root": str(media_root),
            "media_root_free_gib": free_gib,
            "output_dir": str(rt.output_dir),
            "active_engine": rt.engine_manager.get_active_state(),
            "pinned_tag": rt.engine_manager.pinned_tag,
            "available_backends": list(rt.engine_manager.manifest.get("backends", {}).keys()),
        }

    @app.get("/api/settings")
    def api_get_settings() -> Dict[str, Any]:
        return {
            **rt.settings,
            "media_root": str(rt.bundle_store.media_root),
            "output_dir": str(rt.output_dir),
        }

    @app.post("/api/settings")
    def api_update_settings(body: SettingsUpdate) -> Dict[str, Any]:
        if body.theme is not None:
            if body.theme not in {"dark", "light"}:
                raise HTTPException(status_code=400, detail="Theme must be 'dark' or 'light'.")
            rt.settings["theme"] = body.theme
        if body.idle_timeout_sec is not None:
            rt.settings["idle_timeout_sec"] = float(body.idle_timeout_sec)
            rt.adapter.idle_manager.idle_timeout_sec = float(body.idle_timeout_sec)
        if body.media_root is not None and body.media_root.strip():
            set_media_root(Path(body.media_root.strip()), registry_path=rt.registry_path)
        if body.output_dir is not None and body.output_dir.strip():
            rt.set_output_dir(Path(body.output_dir.strip()))
        if body.active_backend is not None:
            if body.active_backend not in {"vulkan", "cuda12", "rocm10", "cpu"}:
                raise HTTPException(status_code=400, detail="Invalid backend pack.")
            if body.active_backend != rt.settings.get("active_backend"):
                rt.set_backend(body.active_backend)
        _save_settings(rt.settings_path, rt.settings)
        return {
            **rt.settings,
            "media_root": str(rt.bundle_store.media_root),
            "output_dir": str(rt.output_dir),
        }

    @app.post("/api/output-dir/open")
    def api_open_output_dir() -> Dict[str, Any]:
        opened = rt.open_output_dir()
        return {"opened": True, "output_dir": str(opened)}

    @app.post("/api/output-dir/pick")
    def api_pick_output_dir() -> Dict[str, Any]:
        if rt._window is None:
            return {"selected": False, "headless": True, "output_dir": str(rt.output_dir)}
        return pick_output_folder_from_window(rt, rt._window)

    @app.post("/api/engine/install")
    def api_engine_install(body: EngineInstallRequest) -> JSONResponse:
        return JSONResponse(status_code=202, content=rt.start_engine_install(body.backend))

    @app.get("/api/engine/status")
    def api_engine_status() -> Dict[str, Any]:
        return rt.snapshot_engine()

    @app.get("/api/catalog")
    def api_catalog() -> Dict[str, Any]:
        backend = str(rt.settings.get("active_backend", "vulkan"))
        hw = probe_hardware(active_backend=backend)
        local_ids = rt.bundle_store.installed_bundle_ids()
        filtered = filter_catalog_for_hardware(
            rt.bundle_store.manifest,
            hw,
            active_backend=backend,
            available_local_bundles=local_ids,
        )
        enriched: List[Dict[str, Any]] = []
        for item in filtered:
            status = rt.bundle_store.bundle_status(item["id"])
            bundle = rt.bundle_store.get_bundle(item["id"])
            enriched.append(
                {
                    **item,
                    "installed": status["installed"],
                    "total_bytes": status["total_bytes"],
                    "missing_bytes": status["missing_bytes"],
                    "defaults": bundle.get("execution", {}).get("defaults", {}),
                    "constraints": bundle.get("execution", {}).get("constraints", {}),
                }
            )
        return {
            "bundles": enriched,
            "media_root": str(rt.bundle_store.media_root),
            "active_backend": backend,
        }

    @app.get("/api/check-fit/{bundle_id}")
    def api_check_fit(
        bundle_id: str,
        width: Optional[int] = Query(default=None, ge=64, le=4096),
        height: Optional[int] = Query(default=None, ge=64, le=4096),
        video_frames: Optional[int] = Query(default=None, ge=1, le=513),
        cfg_scale: Optional[float] = Query(default=None, ge=0.0, le=30.0),
    ) -> Dict[str, Any]:
        try:
            bundle = rt.bundle_store.get_bundle(bundle_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        backend = str(rt.settings.get("active_backend", "vulkan"))
        hw = probe_hardware(active_backend=backend)
        return estimate_check_fit(
            bundle,
            rt.bundle_store.artifacts,
            hw,
            width=width,
            height=height,
            video_frames=video_frames,
            cfg_scale=cfg_scale,
            active_backend=backend,
            available_local_bundles=rt.bundle_store.installed_bundle_ids(),
        )

    @app.post("/api/bundles/{bundle_id}/download")
    def api_download_bundle(bundle_id: str) -> JSONResponse:
        try:
            payload = rt.start_bundle_download(bundle_id)
            return JSONResponse(status_code=202, content=payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/bundles/download/cancel")
    def api_cancel_download() -> Dict[str, Any]:
        rt._dl_cancel.set()
        return {"status": "cancelling"}

    @app.get("/api/bundles/download/status")
    def api_download_status() -> Dict[str, Any]:
        return rt.snapshot_download()

    @app.post("/api/generate")
    def api_generate(body: GenerateBody) -> JSONResponse:
        return JSONResponse(status_code=202, content=rt.start_generation(body))

    @app.get("/api/jobs/current")
    def api_current_job() -> Dict[str, Any]:
        return rt.snapshot_job()

    @app.get("/api/jobs/events")
    def api_job_events(job_id: Optional[str] = Query(default=None)) -> StreamingResponse:
        def _stream():
            last_sent = None
            for _ in range(7200):
                snap = rt.get_job(job_id) if job_id else rt.snapshot_job()
                if snap is None:
                    missing = {"job_id": job_id, "status": "failed", "error": "Job not found."}
                    yield f"data: {json.dumps(missing)}\n\n"
                    break
                encoded = json.dumps(snap)
                if encoded != last_sent:
                    last_sent = encoded
                    yield f"data: {encoded}\n\n"
                status = snap["status"]
                if status in {"failed", "cancelled"}:
                    break
                if status == "completed" and snap.get("result") is not None:
                    break
                if job_id is None and status == "idle":
                    break
                time.sleep(0.25)

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/jobs/cancel")
    def api_cancel_job() -> Dict[str, Any]:
        rt._job_cancel.set()
        sent = rt.adapter.cancel_current()
        return {"status": "cancelling", "sent_to_worker": sent}

    @app.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str) -> Dict[str, Any]:
        snap = rt.get_job(job_id)
        if snap is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return snap

    @app.get("/api/gallery")
    def api_gallery() -> Dict[str, Any]:
        allowed = {".png", ".jpg", ".jpeg", ".webp", ".mp4"}
        items: List[Dict[str, Any]] = []
        if rt.output_dir.is_dir():
            files = sorted(
                (p for p in rt.output_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in files:
                st = p.stat()
                items.append(
                    {
                        "filename": p.name,
                        "url": f"/outputs/{p.name}",
                        "kind": "video" if p.suffix.lower() == ".mp4" else "image",
                        "size_bytes": st.st_size,
                        "created_at": st.st_mtime,
                    }
                )
        return {"items": items}

    @app.delete("/api/gallery/{filename}")
    def api_delete_gallery_item(filename: str) -> Dict[str, Any]:
        target = _safe_child(rt.output_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Output not found.")
        target.unlink()
        return {"deleted": filename}

    return app


app = create_app()


def main() -> int:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("GHoStReel.App.1")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="GHostREEL — Local AI Media Studio")
    parser.add_argument("--api-only", action="store_true", help="Run loopback server without desktop window")
    parser.add_argument("--port", type=int, default=0, help="Override loopback port (default: 5575+)")
    args = parser.parse_args()

    port = args.port if args.port > 0 else _find_available_port(DEFAULT_PORT)
    rt: ReelRuntime = app.state.runtime
    rt.port = port

    try:
        if args.api_only:
            try:
                uvicorn.run(
                    app,
                    host=LOOPBACK_HOST,
                    port=port,
                    log_level="warning",
                    access_log=False,
                )
            finally:
                rt.shutdown()
            return 0

        import webview

        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host=LOOPBACK_HOST,
                port=port,
                log_level="warning",
                access_log=False,
            )
        )
        server_thread = threading.Thread(target=server.run, daemon=True)
        server_thread.start()
        deadline = time.monotonic() + 20.0
        while not server.started and server_thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not server.started:
            server.should_exit = True
            server_thread.join(timeout=5)
            raise RuntimeError(f"GHostREEL failed to start on {LOOPBACK_HOST}:{port}.")

        try:
            _enable_webview2_context_menu()
            js_api = ReelDesktopApi(rt)
            window = webview.create_window(
                "GHostREEL",
                f"http://{LOOPBACK_HOST}:{port}/",
                width=1360,
                height=900,
                min_size=(960, 640),
                background_color="#09090D",
                resizable=True,
                text_select=True,
                js_api=js_api,
            )
            rt._window = window
            icon_path = rt.assets_dir / "ghost_reel.ico"
            start_kwargs: Dict[str, Any] = {}
            if icon_path.is_file():
                try:
                    sig = inspect.signature(webview.start)
                    if "icon" in sig.parameters:
                        start_kwargs["icon"] = str(icon_path)
                except Exception:
                    pass
            webview.start(**start_kwargs)
        finally:
            rt._window = None
            rt.shutdown()
            server.should_exit = True
            server_thread.join(timeout=10)
        return 0
    except Exception as exc:
        rt.shutdown()
        if sys.platform == "win32" and not args.api_only:
            ctypes.windll.user32.MessageBoxW(
                None,
                f"GHostREEL could not start.\n\n{exc}",
                "GHostREEL Startup Error",
                0x10,
            )
        else:
            print(f"GHostREEL startup error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
