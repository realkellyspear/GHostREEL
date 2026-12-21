# SPDX-License-Identifier: MIT
"""Pluggable MediaBackendAdapter interface and sd-server.exe HTTP adapter."""
from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass, field
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import uuid

import requests

from reel.bundle_store import BundleStore
from reel.check_fit import estimate_check_fit
from reel.engine_manager import EngineManager
from reel.hardware import probe_hardware
from reel.job_object import WindowsJobObject
from reel.remuxer import VideoRemuxer
from reel.vram_handoff import DEFAULT_PEER_PORTS, IdleUnloadManager, release_peer_vram

OOM_ERROR_TOKENS = (
    "out_of_memory",
    "out of memory",
    "oom",
    "cudamalloc",
    "vk_error_out_of",
    "device_lost",
    "failed to allocate",
    "not enough memory",
)


class GenerationError(RuntimeError):
    """Raised when generation fails with a non-recoverable error."""


class GenerationCancelled(GenerationError):
    """Raised when a generation job is cancelled by the user."""


class OOMWorkerError(GenerationError):
    """Raised when sd-server reports OOM or crashes unexpectedly during a job."""


def resolve_seed(seed: int) -> int:
    """Resolve negative seeds to a fresh positive 32-bit signed integer."""
    val = int(seed)
    if val < 0:
        return secrets.randbelow((1 << 31) - 1) + 1
    return val


def is_oom_error(code: str = "", message: str = "") -> bool:
    """Return True if an sd-server error code or message indicates VRAM/RAM OOM."""
    combined = f"{code or ''} {message or ''}".lower()
    return any(token in combined for token in OOM_ERROR_TOKENS)


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_image_as_data_uri(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(
        ext, "image/png"
    )
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


@dataclass(frozen=True)
class GenerationRequest:
    """Normalized image or video generation request."""

    bundle_id: str
    prompt: str
    negative_prompt: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    steps: Optional[int] = None
    cfg_scale: Optional[float] = None
    sampling_method: Optional[str] = None
    seed: int = -1
    video_frames: Optional[int] = None
    fps: Optional[int] = None
    init_image_path: Optional[Path] = None
    ref_image_paths: Tuple[Path, ...] = ()
    output_format: Optional[str] = None


@dataclass(frozen=True)
class GenerationProgress:
    """Progress snapshot emitted while polling an active generation job."""

    job_id: str
    status: str
    rung: int
    rung_name: str
    stage: str = ""
    step: int = 0
    total_steps: int = 0
    progress_pct: float = 0.0
    message: str = ""


@dataclass(frozen=True)
class GenerationResult:
    """Final output artifact and execution telemetry for a completed job."""

    job_id: str
    bundle_id: str
    modality: str
    output_path: Path
    rung_used: int
    rung_name: str
    width: int
    height: int
    video_frames: int
    elapsed_sec: float
    seed: int = 0
    encoder_used: Optional[str] = None
    fallback_used: bool = False
    toast: Optional[Dict[str, Any]] = None
    attempts_tried: List[Dict[str, Any]] = field(default_factory=list)


class MediaBackendAdapter(ABC):
    """Shared backend adapter contract for sd-server (v1) and Diffusers (v2)."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Return backend identifier (e.g. 'vulkan', 'cuda12', 'diffusers')."""

    @abstractmethod
    def is_running(self) -> bool:
        """Return True if a worker process is currently alive."""

    @abstractmethod
    def status(self) -> Dict[str, Any]:
        """Return JSON-serializable adapter status for /v1/status."""

    @abstractmethod
    def generate(
        self,
        request: GenerationRequest,
        *,
        progress_cb: Optional[Callable[[GenerationProgress], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> GenerationResult:
        """Run a generation job and return the final local media artifact."""

    @abstractmethod
    def cancel_current(self) -> bool:
        """Request cancellation of the active job, if any."""

    @abstractmethod
    def unload(self) -> None:
        """Stop the worker process and release 100% of GPU VRAM."""


def parse_sd_progress(
    state: Dict[str, Any],
    *,
    job_id: str,
    rung: int,
    rung_name: str,
) -> GenerationProgress:
    """Map sd-server's /sdcpp/v1/jobs/{id} payload into GenerationProgress.

    sd-server emits progress.{stage,detail,pass,completed,total,unit} where
    completed/total may be null during conditioning and numeric during sampling.
    """
    status_str = str(state.get("status") or "").lower()
    progress_obj = state.get("progress") or {}
    preview_obj = state.get("preview") or {}

    raw_step = progress_obj.get("completed")
    if raw_step is None:
        raw_step = progress_obj.get("step")
    if raw_step is None:
        raw_step = preview_obj.get("step")

    raw_total = progress_obj.get("total")
    if raw_total is None:
        raw_total = progress_obj.get("total_steps")
    if raw_total is None:
        raw_total = preview_obj.get("total_steps")

    step = int(raw_step) if isinstance(raw_step, (int, float)) else 0
    total = int(raw_total) if isinstance(raw_total, (int, float)) else 0

    explicit_pct = progress_obj.get("progress")
    if isinstance(explicit_pct, (int, float)):
        pct = float(explicit_pct) * (100.0 if float(explicit_pct) <= 1.0 else 1.0)
    elif total > 0:
        pct = (step / total) * 100.0
    elif status_str == "completed":
        pct = 100.0
    else:
        pct = 0.0

    stage = str(progress_obj.get("stage") or status_str)
    detail = str(progress_obj.get("detail") or "")
    unit = str(progress_obj.get("unit") or "")
    message = detail
    if unit and total > 0:
        message = f"{detail + ' · ' if detail else ''}{step}/{total} {unit}"

    return GenerationProgress(
        job_id=job_id,
        status=status_str,
        rung=rung,
        rung_name=rung_name,
        stage=stage,
        step=step,
        total_steps=total,
        progress_pct=round(max(0.0, min(100.0, pct)), 1),
        message=message,
    )


class SdServerAdapter(MediaBackendAdapter):
    """Drives pinned stable-diffusion.cpp (sd-server.exe) over loopback HTTP."""

    def __init__(
        self,
        *,
        engine_manager: EngineManager,
        bundle_store: BundleStore,
        remuxer: Optional[VideoRemuxer] = None,
        output_dir: Optional[Path] = None,
        active_backend: str = "vulkan",
        idle_timeout_sec: float = 300.0,
        poll_interval_sec: float = 0.25,
        startup_timeout_sec: float = 30.0,
        peer_ports: Sequence[int] = DEFAULT_PEER_PORTS,
        probe_fn: Callable[[], Dict[str, Any]] = probe_hardware,
        peer_settle_sec: float = 0.4,
    ) -> None:
        self.engine_manager = engine_manager
        self.bundle_store = bundle_store
        self.remuxer = remuxer if remuxer is not None else VideoRemuxer()
        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else (engine_manager.root_dir / "outputs")
        )
        self._active_backend = str(active_backend or "vulkan")
        self.poll_interval_sec = max(0.01, float(poll_interval_sec))
        self.startup_timeout_sec = max(1.0, float(startup_timeout_sec))
        self.peer_ports = tuple(peer_ports)
        self.probe_fn = probe_fn
        self.peer_settle_sec = float(peer_settle_sec)

        self._lock = threading.RLock()
        self._job_object: Optional[WindowsJobObject] = None
        self._proc: Optional[subprocess.Popen[Any]] = None
        self._port: Optional[int] = None
        self._current_flags_sig: Optional[Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]]] = None
        self._current_job_id: Optional[str] = None
        self._current_bundle_id: Optional[str] = None
        self._stderr_tail: List[str] = []

        self.idle_manager = IdleUnloadManager(
            unload_callback=self.unload,
            idle_timeout_sec=idle_timeout_sec,
        )

    @property
    def backend_name(self) -> str:
        return self._active_backend

    @property
    def base_url(self) -> Optional[str]:
        with self._lock:
            return f"http://127.0.0.1:{self._port}" if self._port is not None else None

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def status(self) -> Dict[str, Any]:
        running = self.is_running()
        with self._lock:
            return {
                "engine": "GHoSt-Reel",
                "backend": self._active_backend,
                "running": running,
                "state": "loaded" if (running and self._current_bundle_id) else "idle",
                "loaded_model": self._current_bundle_id if running else None,
                "active_job_id": self._current_job_id if running else None,
                "port": self._port if running else None,
            }

    def _drain_stream(self, stream: Any) -> None:
        try:
            for line in iter(stream.readline, b""):
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    with self._lock:
                        self._stderr_tail.append(text)
                        if len(self._stderr_tail) > 80:
                            del self._stderr_tail[0]
        except Exception:
            pass

    def _ensure_worker(
        self,
        cli_flags: Sequence[str],
        env_overrides: Dict[str, str],
    ) -> str:
        """Ensure sd-server.exe is running with matching flags and env."""
        flags_sig = (
            tuple(str(f) for f in cli_flags),
            tuple(sorted((str(k), str(v)) for k, v in env_overrides.items())),
        )
        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._port is not None
                and self._current_flags_sig == flags_sig
            ):
                return f"http://127.0.0.1:{self._port}"

        self.unload()
        exe_path = self.engine_manager.ensure_engine(backend=self._active_backend)
        port = _find_free_loopback_port()

        primary_root = self.bundle_store.media_root
        cmd: List[str] = [
            str(exe_path),
            "--listen-ip",
            "127.0.0.1",
            "--listen-port",
            str(port),
            "--model-dir",
            str(primary_root),
        ]
        primary_resolved = os.path.realpath(str(primary_root)).lower()
        for model_dir in self.bundle_store.search_dirs:
            if os.path.realpath(str(model_dir)).lower() != primary_resolved:
                cmd.extend(["--model-dir", str(model_dir)])
        cmd.extend(str(f) for f in cli_flags)

        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in env_overrides.items()})

        job = WindowsJobObject()
        try:
            proc = job.spawn(
                cmd,
                cwd=str(exe_path.parent),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception:
            job.close()
            raise

        with self._lock:
            self._job_object = job
            self._proc = proc
            self._port = port
            self._current_flags_sig = flags_sig
            self._stderr_tail.clear()

        if proc.stderr is not None:
            threading.Thread(
                target=self._drain_stream, args=(proc.stderr,), daemon=True
            ).start()
        if proc.stdout is not None:
            threading.Thread(
                target=self._drain_stream, args=(proc.stdout,), daemon=True
            ).start()

        base = f"http://127.0.0.1:{port}"
        cap_url = f"{base}/sdcpp/v1/capabilities"
        deadline = time.monotonic() + self.startup_timeout_sec
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                with self._lock:
                    detail = "\n".join(self._stderr_tail[-15:])
                self.unload()
                raise OOMWorkerError(
                    f"sd-server exited during startup (rc={proc.returncode}).\n{detail}"
                )
            try:
                resp = requests.get(cap_url, timeout=1.5)
                if resp.status_code == 200:
                    return base
            except Exception:
                pass
            time.sleep(0.15)

        self.unload()
        raise TimeoutError(f"Timed out waiting for sd-server startup at {cap_url}.")

    def _build_model_selection(self, bundle_id: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        bundle = self.bundle_store.get_bundle(bundle_id)
        status = self.bundle_store.bundle_status(bundle_id)
        if not status["installed"]:
            missing = ", ".join(status["missing_artifacts"])
            raise GenerationError(
                f"Bundle '{bundle_id}' is not fully downloaded. Missing: {missing}"
            )

        models_map: Dict[str, str] = {}
        loras: List[Dict[str, Any]] = []
        for slot, artifact_id in bundle.get("components", {}).items():
            art = self.bundle_store.get_artifact(artifact_id)
            rel_path = f"{art['sdcpp_subdir']}/{art['filename']}"
            if slot in {"lora", "lora_high_noise"}:
                lora_entry: Dict[str, Any] = {
                    "path": rel_path,
                    "multiplier": 1.0,
                }
                if slot == "lora_high_noise":
                    lora_entry["is_high_noise"] = True
                loras.append(lora_entry)
            else:
                models_map[slot] = rel_path

        recipe = str(bundle.get("execution", {}).get("sdcpp_recipe") or bundle_id)
        return {"recipe": recipe, "models": models_map}, loras

    def _build_job_payload(
        self,
        bundle: Dict[str, Any],
        request: GenerationRequest,
        *,
        width: int,
        height: int,
        video_frames: int,
        model_selection: Dict[str, Any],
        loras: Optional[List[Dict[str, Any]]] = None,
        seed: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        defaults = bundle.get("execution", {}).get("defaults", {})
        is_video = bundle.get("modality") == "video"

        steps = int(request.steps if request.steps is not None else defaults.get("steps", 8))
        cfg_scale = float(
            request.cfg_scale if request.cfg_scale is not None else defaults.get("cfg_scale", 1.0)
        )
        sampler = str(
            request.sampling_method
            if request.sampling_method is not None
            else defaults.get("sampling_method", "euler")
        )
        output_format = request.output_format or ("webm" if is_video else "png")
        effective_seed = resolve_seed(request.seed) if seed is None else int(seed)

        payload: Dict[str, Any] = {
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "width": width,
            "height": height,
            "seed": effective_seed,
            "output_format": output_format,
            "model": model_selection,
            "sample_params": {
                "sample_steps": steps,
                "guidance": {"txt_cfg": cfg_scale},
                "sample_method": sampler,
            },
        }
        if loras:
            payload["lora"] = loras
        if request.init_image_path is not None:
            payload["init_image"] = _read_image_as_data_uri(request.init_image_path)
        if request.ref_image_paths:
            payload["ref_images"] = [
                _read_image_as_data_uri(p) for p in request.ref_image_paths
            ]

        if is_video:
            payload["video_frames"] = int(video_frames)
            payload["fps"] = int(request.fps if request.fps is not None else defaults.get("fps", 24))
            return "/sdcpp/v1/vid_gen", payload

        payload["batch_count"] = 1
        return "/sdcpp/v1/img_gen", payload

    def _extract_media_bytes(
        self,
        is_video: bool,
        result_payload: Dict[str, Any],
    ) -> Tuple[bytes, str]:
        if is_video:
            b64 = result_payload.get("b64_json")
            fmt = str(result_payload.get("output_format") or "webm").lstrip(".").lower()
            if not b64:
                raise GenerationError("Video job completed without result.b64_json.")
            return base64.b64decode(b64), fmt

        images = result_payload.get("images") or []
        if not images or not images[0].get("b64_json"):
            raise GenerationError("Image job completed without result.images[0].b64_json.")
        fmt = str(result_payload.get("output_format") or "png").lstrip(".").lower()
        return base64.b64decode(images[0]["b64_json"]), fmt

    def _execute_single_attempt(
        self,
        *,
        base_url: str,
        endpoint: str,
        payload: Dict[str, Any],
        is_video: bool,
        rung: int,
        rung_name: str,
        progress_cb: Optional[Callable[[GenerationProgress], None]],
        cancel_event: Optional[threading.Event],
    ) -> Tuple[str, bytes, str]:
        submit_url = f"{base_url}{endpoint}"
        try:
            resp = requests.post(submit_url, json=payload, timeout=30)
        except requests.RequestException as exc:
            raise OOMWorkerError(f"sd-server unreachable during submit: {exc}") from exc

        if resp.status_code != 202:
            body_text = resp.text[:400]
            if is_oom_error(message=body_text):
                raise OOMWorkerError(f"OOM on job submit ({resp.status_code}): {body_text}")
            raise GenerationError(f"sd-server rejected job ({resp.status_code}): {body_text}")

        job_info = resp.json()
        job_id = str(job_info["id"])
        poll_path = str(job_info.get("poll_url") or f"/sdcpp/v1/jobs/{job_id}")
        poll_url = f"{base_url}{poll_path}"

        with self._lock:
            self._current_job_id = job_id

        cancel_sent = False
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set() and not cancel_sent:
                    cancel_sent = True
                    try:
                        requests.post(f"{base_url}/sdcpp/v1/jobs/{job_id}/cancel", timeout=5)
                    except Exception:
                        pass

                with self._lock:
                    proc = self._proc
                if proc is not None and proc.poll() is not None:
                    with self._lock:
                        detail = "\n".join(self._stderr_tail[-10:])
                    raise OOMWorkerError(
                        f"sd-server crashed mid-job (rc={proc.returncode}).\n{detail}"
                    )

                try:
                    p_resp = requests.get(poll_url, timeout=10)
                except requests.RequestException as exc:
                    raise OOMWorkerError(f"Lost connection to sd-server while polling: {exc}") from exc

                if p_resp.status_code != 200:
                    raise GenerationError(
                        f"Job poll failed (HTTP {p_resp.status_code}): {p_resp.text[:300]}"
                    )

                state = p_resp.json()
                status_str = str(state.get("status") or "").lower()
                if progress_cb is not None:
                    progress_cb(
                        parse_sd_progress(
                            state,
                            job_id=job_id,
                            rung=rung,
                            rung_name=rung_name,
                        )
                    )

                if status_str == "completed":
                    raw_bytes, fmt = self._extract_media_bytes(
                        is_video, state.get("result") or {}
                    )
                    return job_id, raw_bytes, fmt

                if status_str == "cancelled":
                    raise GenerationCancelled(f"Job {job_id} was cancelled.")

                if status_str == "failed":
                    err = state.get("error") or {}
                    err_code = str(err.get("code") or "")
                    err_msg = str(err.get("message") or "Generation failed.")
                    if is_oom_error(err_code, err_msg):
                        raise OOMWorkerError(f"{err_code}: {err_msg}")
                    raise GenerationError(f"{err_code}: {err_msg}")

                time.sleep(self.poll_interval_sec)
        finally:
            with self._lock:
                if self._current_job_id == job_id:
                    self._current_job_id = None

    def generate(
        self,
        request: GenerationRequest,
        *,
        progress_cb: Optional[Callable[[GenerationProgress], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> GenerationResult:
        """Generate media using 3-phase CHECK FIT + automatic 7-rung OOM retry."""
        self.idle_manager.mark_busy()
        t0 = time.perf_counter()
        attempts_tried: List[Dict[str, Any]] = []
        try:
            with self._lock:
                exclude_port = self._port
            handoff = release_peer_vram(
                ports=self.peer_ports,
                exclude_port=exclude_port,
                settle_sec=self.peer_settle_sec,
                probe_fn=self.probe_fn,
            )
            hw_info = handoff["hardware"]

            bundle = self.bundle_store.get_bundle(request.bundle_id)
            local_bundles = self.bundle_store.installed_bundle_ids()
            fit = estimate_check_fit(
                bundle,
                self.bundle_store.artifacts,
                hw_info,
                width=request.width,
                height=request.height,
                video_frames=request.video_frames,
                cfg_scale=request.cfg_scale,
                active_backend=self._active_backend,
                available_local_bundles=local_bundles,
            )

            start_rung = int(fit["recommended_rung"])
            runnable = [
                a
                for a in fit["attempts"]
                if int(a["rung"]) >= start_rung and a.get("available", True)
            ]
            if not runnable:
                raise GenerationError(f"No runnable load attempts available for {request.bundle_id}.")

            defaults = bundle.get("execution", {}).get("defaults", {})
            base_w = int(request.width if request.width is not None else defaults.get("width", 1024))
            base_h = int(request.height if request.height is not None else defaults.get("height", 1024))
            base_f = int(
                request.video_frames
                if request.video_frames is not None
                else defaults.get("video_frames", 1)
            )
            resolved_seed = resolve_seed(request.seed)

            last_oom: Optional[Exception] = None
            for attempt in runnable:
                rung = int(attempt["rung"])
                rung_name = str(attempt["name"])
                active_bundle_id = request.bundle_id
                active_bundle = bundle
                eff_w, eff_h, eff_f = base_w, base_h, base_f
                toast_payload: Optional[Dict[str, Any]] = None

                if rung == 5 and attempt.get("downgrade_bundle_id"):
                    active_bundle_id = str(attempt["downgrade_bundle_id"])
                    active_bundle = self.bundle_store.get_bundle(active_bundle_id)
                    if attempt.get("ui_toast"):
                        toast_payload = {
                            "level": "info",
                            "rung": rung,
                            "message": str(attempt["ui_toast"]),
                            "adjustments": {"bundle_id": active_bundle_id},
                        }
                elif rung == 6:
                    eff_w = int(attempt.get("adjusted_width", base_w))
                    eff_h = int(attempt.get("adjusted_height", base_h))
                    eff_f = int(attempt.get("adjusted_video_frames", base_f))
                    toast_payload = {
                        "level": "info",
                        "rung": rung,
                        "message": str(attempt.get("ui_toast") or "Adjusted output size to fit VRAM."),
                        "adjustments": {
                            "width": eff_w,
                            "height": eff_h,
                            "video_frames": eff_f,
                        },
                    }

                model_selection, loras = self._build_model_selection(active_bundle_id)
                is_video = active_bundle.get("modality") == "video"
                endpoint, payload = self._build_job_payload(
                    active_bundle,
                    request,
                    width=eff_w,
                    height=eff_h,
                    video_frames=eff_f,
                    model_selection=model_selection,
                    loras=loras,
                    seed=resolved_seed,
                )

                try:
                    base_url = self._ensure_worker(
                        attempt.get("cli_flags", []),
                        attempt.get("env", {}),
                    )
                    with self._lock:
                        self._current_bundle_id = active_bundle_id
                    job_id, raw_bytes, out_ext = self._execute_single_attempt(
                        base_url=base_url,
                        endpoint=endpoint,
                        payload=payload,
                        is_video=is_video,
                        rung=rung,
                        rung_name=rung_name,
                        progress_cb=progress_cb,
                        cancel_event=cancel_event,
                    )
                except OOMWorkerError as exc:
                    last_oom = exc
                    attempts_tried.append(
                        {"rung": rung, "name": rung_name, "error": str(exc)}
                    )
                    self.unload()
                    continue

                attempts_tried.append({"rung": rung, "name": rung_name, "status": "ok"})
                self.output_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                raw_path = self.output_dir / f"ghostreel_{stamp}_{uuid.uuid4().hex[:6]}.{out_ext}"
                raw_path.write_bytes(raw_bytes)

                final_path = raw_path
                encoder_used: Optional[str] = None
                fallback_used = False
                if is_video:
                    mp4_path = raw_path.with_suffix(".mp4")
                    remux_res = self.remuxer.ensure_webview_mp4(
                        raw_path,
                        output_path=mp4_path,
                        remove_source=(raw_path.resolve() != mp4_path.resolve()),
                    )
                    final_path = remux_res.output_path
                    encoder_used = remux_res.encoder_used
                    fallback_used = remux_res.fallback_used

                elapsed = round(time.perf_counter() - t0, 3)
                return GenerationResult(
                    job_id=job_id,
                    bundle_id=active_bundle_id,
                    modality="video" if is_video else "image",
                    output_path=final_path,
                    rung_used=rung,
                    rung_name=rung_name,
                    width=eff_w,
                    height=eff_h,
                    video_frames=eff_f,
                    elapsed_sec=elapsed,
                    seed=resolved_seed,
                    encoder_used=encoder_used,
                    fallback_used=fallback_used,
                    toast=toast_payload,
                    attempts_tried=attempts_tried,
                )

            raise GenerationError(
                f"All CHECK FIT ladder rungs failed due to OOM or worker crash. Last error: {last_oom}"
            )
        finally:
            self.idle_manager.mark_idle()

    def cancel_current(self) -> bool:
        with self._lock:
            job_id = self._current_job_id
            port = self._port
        if not job_id or port is None:
            return False
        try:
            resp = requests.post(
                f"http://127.0.0.1:{port}/sdcpp/v1/jobs/{job_id}/cancel",
                timeout=5,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def unload(self) -> None:
        with self._lock:
            job = self._job_object
            self._job_object = None
            proc = self._proc
            self._proc = None
            self._port = None
            self._current_flags_sig = None
            self._current_job_id = None
            self._current_bundle_id = None

        if job is not None:
            job.close()
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass

    def shutdown(self) -> None:
        self.idle_manager.shutdown()
        self.unload()
