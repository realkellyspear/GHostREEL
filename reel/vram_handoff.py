# SPDX-License-Identifier: MIT
"""Suite-wide loopback VRAM handoff and idle sd-server auto-unload manager."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import requests

from reel.hardware import probe_hardware

DEFAULT_PEER_PORTS: Sequence[int] = tuple(range(5555, 5565))


def _peer_has_resident_model(payload: Dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    if payload.get("resident_model") or payload.get("loaded_model"):
        return True
    state = str(payload.get("state") or "").strip().lower()
    if state in {"loaded", "ready_loaded", "busy"}:
        return True
    runtime = payload.get("runtime")
    if isinstance(runtime, dict) and str(runtime.get("state") or "").lower() == "loaded":
        return True
    return False


def release_peer_vram(
    *,
    ports: Sequence[int] = DEFAULT_PEER_PORTS,
    exclude_port: Optional[int] = None,
    status_timeout: float = 0.35,
    unload_timeout: float = 5.0,
    settle_sec: float = 0.4,
    probe_fn: Callable[[], Dict[str, Any]] = probe_hardware,
) -> Dict[str, Any]:
    """Ask running GHost suite peers on 127.0.0.1:5555..5564 to release GPU VRAM.

    Loopback requests omit any Origin header so peers like GHostPCP authorize them
    via local loopback trust.
    """
    released_peers: List[Dict[str, Any]] = []
    headers = {"User-Agent": "GHostREEL/0.1.0"}

    for port in ports:
        if exclude_port is not None and int(port) == int(exclude_port):
            continue
        status_url = f"http://127.0.0.1:{int(port)}/v1/status"
        try:
            resp = requests.get(status_url, headers=headers, timeout=status_timeout)
            if resp.status_code != 200:
                continue
            status_data = resp.json()
        except Exception:
            continue

        if not _peer_has_resident_model(status_data):
            continue

        engine_name = str(status_data.get("engine") or "unknown")
        model_name = str(
            status_data.get("resident_model")
            or status_data.get("loaded_model")
            or ""
        )

        unloaded = False
        endpoint_used = ""
        for unload_path in ("/v1/unload", "/internal/release-vram"):
            unload_url = f"http://127.0.0.1:{int(port)}{unload_path}"
            try:
                u_resp = requests.post(
                    unload_url,
                    headers=headers,
                    timeout=unload_timeout,
                )
                if u_resp.status_code == 200:
                    unloaded = True
                    endpoint_used = unload_path
                    break
                if u_resp.status_code != 404:
                    break
            except Exception:
                break

        if unloaded:
            released_peers.append(
                {
                    "port": int(port),
                    "engine": engine_name,
                    "model": model_name,
                    "endpoint": endpoint_used,
                }
            )

    if released_peers and settle_sec > 0.0:
        time.sleep(settle_sec)

    fresh_hw = probe_fn()
    return {
        "released_peers": released_peers,
        "vram_released": len(released_peers) > 0,
        "hardware": fresh_hw,
    }


class IdleUnloadManager:
    """Thread-safe idle timeout scheduler for releasing sd-server VRAM."""

    def __init__(
        self,
        unload_callback: Callable[[], None],
        idle_timeout_sec: float = 300.0,
    ) -> None:
        self._unload_callback = unload_callback
        self._idle_timeout_sec = max(0.0, float(idle_timeout_sec))
        self._lock = threading.Lock()
        self._busy = False
        self._shutdown = False
        self._timer: Optional[threading.Timer] = None

    @property
    def idle_timeout_sec(self) -> float:
        return self._idle_timeout_sec

    @idle_timeout_sec.setter
    def idle_timeout_sec(self, value: float) -> None:
        with self._lock:
            self._idle_timeout_sec = max(0.0, float(value))

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _on_timeout(self) -> None:
        with self._lock:
            if self._busy or self._shutdown:
                return
            self._timer = None
        try:
            self._unload_callback()
        except Exception:
            pass

    def mark_busy(self) -> None:
        """Mark worker active and cancel any pending idle unload."""
        with self._lock:
            self._busy = True
            self._cancel_timer_locked()

    def mark_idle(self) -> None:
        """Mark worker idle and schedule unload after idle_timeout_sec."""
        with self._lock:
            self._busy = False
            self._cancel_timer_locked()
            if self._shutdown or self._idle_timeout_sec <= 0.0:
                return
            timer = threading.Timer(self._idle_timeout_sec, self._on_timeout)
            timer.daemon = True
            self._timer = timer
            timer.start()

    def cancel(self) -> None:
        """Cancel any scheduled unload without shutting down permanently."""
        with self._lock:
            self._cancel_timer_locked()

    def shutdown(self) -> None:
        """Cancel any scheduled unload and prevent future timers."""
        with self._lock:
            self._shutdown = True
            self._cancel_timer_locked()
