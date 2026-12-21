# SPDX-License-Identifier: MIT
"""Build the standalone zero-Python GHoSt Reel Windows bundle (dist/GHoStReel/).

Run from the repository root:
    python build_reel.py

Generates assets/ghost_reel.ico from assets/ghost_reel_white.png, stages the
pinned Vulkan sd-server.exe and an authentic LGPL FFmpeg build, and packages
GHoStReel.exe via PyInstaller (--onedir --windowed).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import requests
from PIL import Image

from reel.engine_manager import EngineManager
from reel.job_object import CREATE_NO_WINDOW

ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
DIST_DIR = ROOT / "dist" / "GHoStReel"
WORK_DIR = ROOT / "build"
ICON_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def generate_app_icon(src_png: Path, dest_ico: Path) -> Path:
    """Generate a crisp multi-resolution Windows .ico from ghost_reel_white.png."""
    if not src_png.is_file():
        raise FileNotFoundError(f"Logo PNG not found: {src_png}")

    img = Image.open(src_png).convert("RGBA")
    alpha = img.getchannel("A")
    bbox = alpha.getbbox()
    if bbox:
        img = img.crop(bbox)

    w, h = img.size
    side = max(w, h)
    pad = max(8, int(round(side * 0.05)))
    canvas_size = side + pad * 2
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
    canvas.paste(img, ((canvas_size - w) // 2, (canvas_size - h) // 2), img)

    dest_ico.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest_ico, format="ICO", sizes=ICON_SIZES)
    print(f"[build] Generated multi-size icon: {dest_ico} ({dest_ico.stat().st_size:,} bytes)")
    return dest_ico


def _is_lgpl_ffmpeg_valid(ffmpeg_exe: Path) -> bool:
    if not ffmpeg_exe.is_file():
        return False
    try:
        flags = CREATE_NO_WINDOW if sys.platform == "win32" else 0
        ver = subprocess.run(
            [str(ffmpeg_exe), "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=flags,
        )
        if ver.returncode != 0:
            return False
        if "--enable-gpl" in (ver.stdout or ""):
            return False
        enc = subprocess.run(
            [str(ffmpeg_exe), "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=flags,
        )
        enc_out = enc.stdout or ""
        return ("h264_mf" in enc_out) or ("libopenh264" in enc_out)
    except Exception:
        return False


def stage_lgpl_ffmpeg(dest_dir: Path, cache_dir: Path) -> Path:
    """Download and verify an authentic LGPL Windows FFmpeg shared build."""
    ffmpeg_exe = dest_dir / "ffmpeg.exe"
    if _is_lgpl_ffmpeg_valid(ffmpeg_exe) and (dest_dir / "ffprobe.exe").is_file():
        print(f"[build] Reusing verified LGPL FFmpeg: {ffmpeg_exe}")
        return ffmpeg_exe

    rel_url = "https://api.github.com/repos/BtbN/FFmpeg-Builds/releases/latest"
    resp = requests.get(rel_url, headers={"User-Agent": "GHostReeL-Builder/0.1"}, timeout=20)
    resp.raise_for_status()
    assets = resp.json().get("assets", [])

    candidates = [
        a for a in assets
        if "win64-lgpl-shared" in str(a.get("name", "")) and str(a.get("name", "")).endswith(".zip")
    ]
    if not candidates:
        raise RuntimeError("Could not find win64-lgpl-shared zip in BtbN FFmpeg latest release.")

    preferred = next(
        (a for a in candidates if "n8.1" in a["name"] or "n9.1" in a["name"]),
        candidates[0],
    )
    name = str(preferred["name"])
    dl_url = str(preferred["browser_download_url"])
    digest_raw = str(preferred.get("digest") or "")
    expected_sha = digest_raw.split(":", 1)[1].lower() if digest_raw.startswith("sha256:") else ""

    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / name
    print(f"[build] Downloading LGPL FFmpeg: {name} ({preferred['size'] / 1e6:.1f} MB)...")

    hasher = hashlib.sha256()
    with requests.get(dl_url, stream=True, timeout=(20, 180), allow_redirects=True) as r:
        r.raise_for_status()
        with zip_path.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                hasher.update(chunk)

    actual_sha = hasher.hexdigest().lower()
    if expected_sha and actual_sha != expected_sha:
        zip_path.unlink(missing_ok=True)
        raise ValueError(f"LGPL FFmpeg SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                parts = Path(info.filename).parts
                filename = parts[-1]
                low = filename.lower()
                # Extract ONLY ffmpeg.exe, ffprobe.exe, runtime DLLs, and LICENSE.txt.
                keep = (
                    ("bin" in parts and (low in {"ffmpeg.exe", "ffprobe.exe"} or low.endswith(".dll")))
                    or (len(parts) == 2 and low == "license.txt")
                )
                if not keep:
                    continue
                target = dest_dir / filename
                with zf.open(info) as src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
    finally:
        zip_path.unlink(missing_ok=True)

    if not _is_lgpl_ffmpeg_valid(ffmpeg_exe):
        raise RuntimeError("Staged FFmpeg failed LGPL or H.264 encoder verification.")
    print(f"[build] Staged verified LGPL FFmpeg in {dest_dir}")
    return ffmpeg_exe


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def build() -> Path:
    banner_png = ASSETS_DIR / "app_title_banner.png"
    if not banner_png.is_file():
        raise FileNotFoundError(f"Sidebar title banner PNG not found: {banner_png}")

    icon_path = generate_app_icon(
        ASSETS_DIR / "ghost_reel_white.png",
        ASSETS_DIR / "ghost_reel.ico",
    )

    engine_mgr = EngineManager(root_dir=ROOT)
    sd_server_exe = engine_mgr.ensure_engine("vulkan")
    print(f"[build] Pinned Vulkan sd-server ready: {sd_server_exe}")

    ffmpeg_stage = ROOT / "engines" / "ffmpeg"
    stage_lgpl_ffmpeg(ffmpeg_stage, ROOT / "engines" / "_cache")

    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)

    excludes = [
        "torch", "torchvision", "torchaudio", "PyQt6", "PyQt5", "PySide6",
        "tkinter", "matplotlib", "scipy", "numpy", "pandas", "PIL", "pytest",
        "llama_cpp", "onnxruntime", "sounddevice", "soundfile", "sklearn",
    ]
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name", "GHoStReel",
        "--distpath", str(ROOT / "dist"),
        "--workpath", str(WORK_DIR),
        "--specpath", str(ROOT),
        "--icon", str(icon_path),
        "--add-data", f"{ROOT / 'ghost_reel.html'};.",
        "--add-data", f"{ASSETS_DIR};assets",
        "--add-data", f"{ROOT / 'catalog'};catalog",
        "--collect-submodules", "webview",
        "--hidden-import", "webview.platforms.winforms",
        "--hidden-import", "uvicorn.logging",
        "--hidden-import", "uvicorn.loops.auto",
        "--hidden-import", "uvicorn.protocols.http.auto",
        "--hidden-import", "uvicorn.protocols.http.h11_impl",
        "--hidden-import", "uvicorn.lifespan.on",
    ]
    for mod in excludes:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(ROOT / "ghost_reel.py"))

    print("[build] Running PyInstaller...")
    subprocess.check_call(cmd, cwd=ROOT)

    # Stage pinned Vulkan sd-server runtime next to GHoStReel.exe (read-only install dir).
    dist_vulkan = DIST_DIR / "engines" / "vulkan"
    dist_vulkan.mkdir(parents=True, exist_ok=True)
    for item in sd_server_exe.parent.iterdir():
        if item.is_file() and (item.suffix.lower() in {".exe", ".dll"} or item.name.lower() == "license"):
            shutil.copy2(item, dist_vulkan / item.name)

    # Stage verified LGPL FFmpeg runtime next to GHoStReel.exe.
    dist_ffmpeg = DIST_DIR / "engines" / "ffmpeg"
    dist_ffmpeg.mkdir(parents=True, exist_ok=True)
    for item in ffmpeg_stage.iterdir():
        if item.is_file():
            shutil.copy2(item, dist_ffmpeg / item.name)

    if WORK_DIR.is_dir():
        shutil.rmtree(WORK_DIR, ignore_errors=True)

    exe_path = DIST_DIR / "GHoStReel.exe"
    total_mb = _dir_size_bytes(DIST_DIR) / (1024 * 1024)
    exe_mb = exe_path.stat().st_size / (1024 * 1024)
    print(f"[build] Built {exe_path} ({exe_mb:.2f} MB exe, {total_mb:.2f} MB total onedir)")
    return DIST_DIR


if __name__ == "__main__":
    build()
