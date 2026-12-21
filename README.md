<p align="center">
  <img src="assets/app_title_banner.png" alt="GHostREEL" width="260">
</p>

<p align="center">
  <strong>GPU HOST to RENDER EVERYTHING EXPLICITLY LOCALLY</strong>
</p>

<p align="center">
  A portable, zero-dependency Windows 11 desktop studio for local AI image and video generation.
</p>

---

## What is GHostREEL?

**GHostREEL** is a free, open-source (MIT), local-first Windows 11 desktop application for generating images and videos on your own GPU—with no Python installation, no Docker containers, and no node graphs.

Under the hood, GHostREEL pairs a minimal desktop shell (Edge WebView2 + loopback FastAPI on `127.0.0.1`) with [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) (`sd-server`) running on Vulkan by default, plus automatic 3-phase **`CHECK FIT`** VRAM estimation and a 7-rung OOM fallback ladder so models adapt cleanly to your GPU memory. Once a model bundle is downloaded, generation runs **100% offline**.

## Key Highlights

- **Zero Setup:** Portable Windows executable with pinned `sd-server` (Vulkan) and LGPL FFmpeg included—no Python or ComfyUI required.
- **Built-In Model Catalog:** Normalized, resumable downloads with SHA-256 verification and automatic shared-encoder deduplication:
  - **Z-Image-Turbo** (Fast Image — INT8 & Q4_K_M)
  - **Wan 2.2 TI2V-5B** (Silent Video — FP16 & Q4_K_M, with 25-step balanced default)
  - **Wan 2.2 A14B MoE** (Silent Video — Q4_K_M + 4-step LoRA)
  - **Qwen-Image-2.1 Turbo** (Research / Non-Commercial) & **Qwen-Image-2512** (Apache 2.0)
- **Native Video Playback:** LGPL-clean FFmpeg remuxing (`h264_mf` with `libopenh264` fallback and `+faststart`, zero GPL encoders) so generated videos play natively inside the Studio preview and Gallery.
- **Built-In Gallery & Custom Output Folder:** Preview renders in a lightbox, delete or download items, choose any save directory in Settings via a native Windows folder picker, or open it directly in Explorer.
- **Strict Two-Theme Monochrome UI:** High-contrast **Dark** and **Light** modes with crisp monochrome inline SVG icons and built-in **Help** (`?`) and **Info** (`i`) modals.
- **Clean GPU Lifecycle:** One-click **Release VRAM**, configurable idle auto-unload, loopback suite handoff (`/v1/status`, `/v1/unload`, `/internal/release-vram`), and Windows Job Object process teardown (zero lingering `sd-server.exe` processes).

## Quick Start (Windows Portable Release)

1. Download **`GHoStReel-v0.1.0-win64-portable.zip`** from [GitHub Releases](https://github.com/realkellyspear/GHostREEL/releases).
2. Extract the archive to any folder on your PC.
3. Run **`GHoStReel.exe`**.
4. Open **Models** in the sidebar to download a model bundle, then switch back to **Studio**, enter a prompt, and click **Generate**.

> **Tip:** User settings, engine packs, and logs are stored in `%LOCALAPPDATA%\GHoStReel` (or the directory set in `GHOST_REEL_DATA_DIR`), and generated media is saved to your configured **Output Folder**.

## Running from Source

### Prerequisites
- Windows 11 (x64) with Microsoft Edge WebView2 Runtime
- Python 3.11+

### Setup & Launch
```powershell
pip install -r requirements.txt
# Optional for running build_reel.py and full test suite:
pip install pillow httpx

python ghost_reel.py
```

### Running the Unit Test Suite
```powershell
python -m unittest discover -s tests -v
```

### Building the Standalone Bundle & Portable Zip
```powershell
python build_reel.py
python package_release.py
```
This stages the pinned Vulkan `sd-server.exe` and verified LGPL FFmpeg shared build, produces `dist/GHoStReel/GHoStReel.exe`, and packages `release/GHoStReel-v0.1.0-win64-portable.zip` with a SHA-256 checksum manifest.

## License & Third-Party Notices

- **GHostREEL** is released under the **MIT License** — see [`LICENSE`](LICENSE).
- Third-party components—including **`stable-diffusion.cpp`** (MIT) and **FFmpeg** (Windows **LGPL-2.1+** shared build, compiled without `--enable-gpl` and with zero `libx264`/`libx265` encoders)—are documented in [`THIRD_PARTY_LICENSES.txt`](THIRD_PARTY_LICENSES.txt).
- Downloaded AI model weights carry their own upstream licenses (displayed as badges in the app and auto-saved alongside bundles where required).

## Publisher & Contact

- **Repository:** https://github.com/realkellyspear/GHostREEL
- **Publisher:** [Wilde Mind Press](https://www.wildemindpress.com)
- **Contact:** [info@wildemindpress.com](mailto:info@wildemindpress.com)
