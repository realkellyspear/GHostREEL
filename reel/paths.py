# SPDX-License-Identifier: MIT
"""Frozen-bundle and portable-mode path resolution for GHoSt Reel.

Read-only resources (ghost_reel.html, assets/, catalog/) resolve via sys._MEIPASS
when frozen. Writable state (engines/, outputs/, settings, logs) routes to
%LOCALAPPDATA%\\GHoStReel (or GHOST_REEL_DATA_DIR when set) so the app runs
cleanly from read-only install folders such as Program Files.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

APP_FOLDER_NAME = "GHoStReel"


def is_frozen() -> bool:
    """Return True when executing inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def get_install_dir() -> Path:
    """Return the read-only install directory (beside GHoStReel.exe when frozen)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_dir() -> Path:
    """Return the read-only bundled resource root (_MEIPASS when frozen)."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Return the writable data directory for settings, outputs, engines, and logs."""
    override = str(os.environ.get("GHOST_REEL_DATA_DIR") or "").strip()
    if override:
        return Path(override)
    if is_frozen():
        local_app_data = str(os.environ.get("LOCALAPPDATA") or "").strip()
        base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
        return base / APP_FOLDER_NAME
    return Path(__file__).resolve().parent.parent


def resolve_resource(rel_path: str) -> Path:
    """Locate a read-only resource under _MEIPASS/resource dir, then install dir."""
    res_candidate = get_resource_dir() / rel_path
    if res_candidate.exists():
        return res_candidate
    inst_candidate = get_install_dir() / rel_path
    if inst_candidate.exists():
        return inst_candidate
    return res_candidate
