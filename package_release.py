# SPDX-License-Identifier: MIT
"""Package GHostREEL release archive, checksum manifest, licenses, and Inno script."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import zipfile

from reel import __version__

ROOT = Path(__file__).resolve().parent
DIST_DIR = ROOT / "dist" / "GHostREEL"
RELEASE_DIR = ROOT / "release"
EXCLUDE_DIRS = {"outputs", ".venv", "tests", "__pycache__", "_cache"}
EXCLUDE_EXTS = {".log", ".part", ".pyc"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def write_third_party_licenses(dest_path: Path) -> Path:
    manifest = json.loads((ROOT / "catalog" / "engine_manifest.json").read_text(encoding="utf-8"))
    pinned_tag = manifest.get("pinned_tag", "unknown")
    text = f"""GHostREEL — Third-Party Licenses & Notices
==========================================

GHostREEL itself is licensed under the MIT License (see LICENSE).

1. stable-diffusion.cpp ({pinned_tag})
   License: MIT License
   Repository: https://github.com/leejet/stable-diffusion.cpp
   Bundled binary: engines/vulkan/sd-server.exe (Vulkan baseline only).
   Note: Optional NVIDIA CUDA 12.8 and AMD ROCm 10.1 packs are downloaded
   separately on demand by the user and are NOT bundled in this release.

2. FFmpeg (Windows LGPL Shared Build)
   License: GNU Lesser General Public License v2.1 or later (LGPL-2.1+)
   Source: https://github.com/BtbN/FFmpeg-Builds (win64-lgpl-shared)
   Bundled binaries: engines/ffmpeg/ffmpeg.exe, ffprobe.exe, and LGPL DLLs.
   Note: Built WITHOUT --enable-gpl (no libx264/libx265). Encoding uses
   Windows Media Foundation (h264_mf) with libopenh264 fallback and native AAC.
   See engines/ffmpeg/LICENSE.txt for the full FFmpeg license notice.

3. Core Python Runtime Dependencies
   - FastAPI (MIT License) — https://github.com/fastapi/fastapi
   - Uvicorn (BSD-3-Clause License) — https://github.com/encode/uvicorn
   - Pydantic (MIT License) — https://github.com/pydantic/pydantic
   - PyWebView (BSD-3-Clause License) — https://github.com/r0x0r/pywebview
   - Requests (Apache License 2.0) — https://github.com/psf/requests
   - PyInstaller Bootloader (GPLv2 with bootloader exception permitting MIT apps)
"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(text, encoding="utf-8")
    return dest_path


def write_inno_script(dest_path: Path, version: str) -> Path:
    iss = f"""#define MyAppName "GHostREEL"
#define MyAppVersion "{version}"
#define MyAppPublisher "Kelly Spear / Wilde Mind Press"
#define MyAppExeName "GHostREEL.exe"

[Setup]
AppId={{{{7B4F6B2D-9B7A-4F8B-A1E2-3D4C5E6F7A8B}}}}
AppName={{#MyAppName}}
AppVersion={{#MyAppVersion}}
AppPublisher={{#MyAppPublisher}}
DefaultDirName={{autopf}}\\GHostREEL
DefaultGroupName={{#MyAppName}}
DisableProgramGroupPage=yes
OutputDir=.
OutputBaseFilename=GHostREEL-v{{#MyAppVersion}}-win64-setup
SetupIconFile=..\\assets\\ghost_reel.ico
Compression=lzma2/max
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\\LICENSE

[Files]
Source: "..\\dist\\GHostREEL\\*"; DestDir: "{{app}}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{{group}}\\{{#MyAppName}}"; Filename: "{{app}}\\{{#MyAppExeName}}"
Name: "{{autodesktop}}\\{{#MyAppName}}"; Filename: "{{app}}\\{{#MyAppExeName}}"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional icons:"; Flags: unchecked

[Run]
Filename: "{{app}}\\{{#MyAppExeName}}"; Description: "Launch {{#MyAppName}}"; Flags: nowait postinstall skipifsilent
"""
    dest_path.write_text(iss, encoding="utf-8")
    return dest_path


def package() -> dict:
    if not (DIST_DIR / "GHostREEL.exe").is_file():
        raise FileNotFoundError(f"Built executable not found: {DIST_DIR / 'GHostREEL.exe'}. Run build_reel.py first.")

    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    notices_path = write_third_party_licenses(ROOT / "THIRD_PARTY_LICENSES.txt")
    shutil.copy2(ROOT / "LICENSE", DIST_DIR / "LICENSE")
    shutil.copy2(notices_path, DIST_DIR / "THIRD_PARTY_LICENSES.txt")

    zip_name = f"GHostREEL-v{__version__}-win64-portable.zip"
    zip_path = RELEASE_DIR / zip_name
    if zip_path.exists():
        zip_path.unlink()

    file_count = 0
    uncompressed_bytes = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(DIST_DIR.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(DIST_DIR)
            if any(part in EXCLUDE_DIRS for part in rel.parts):
                continue
            if path.suffix.lower() in EXCLUDE_EXTS:
                continue
            arcname = Path("GHostREEL") / rel
            zf.write(path, arcname=str(arcname))
            file_count += 1
            uncompressed_bytes += path.stat().st_size

    zip_bytes = zip_path.stat().st_size
    zip_sha = _sha256_file(zip_path)

    sha_path = RELEASE_DIR / f"{zip_name}.sha256"
    sha_path.write_text(f"{zip_sha}  {zip_name}\n", encoding="utf-8")

    iss_path = write_inno_script(RELEASE_DIR / "GHostREEL.iss", __version__)
    iscc = shutil.which("ISCC") or shutil.which("iscc")
    installer_path = None
    if iscc:
        subprocess.check_call([iscc, str(iss_path)], cwd=RELEASE_DIR)
        candidate = RELEASE_DIR / f"GHostREEL-v{__version__}-win64-setup.exe"
        if candidate.is_file():
            installer_path = str(candidate)

    manifest = {
        "name": "GHostREEL",
        "version": __version__,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "archive": zip_name,
        "archive_bytes": zip_bytes,
        "archive_mb": round(zip_bytes / (1024 * 1024), 2),
        "uncompressed_bytes": uncompressed_bytes,
        "uncompressed_mb": round(uncompressed_bytes / (1024 * 1024), 2),
        "file_count": file_count,
        "sha256": zip_sha,
        "inno_script": iss_path.name,
        "installer_exe": installer_path,
    }
    (RELEASE_DIR / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    package()
