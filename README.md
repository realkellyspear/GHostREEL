<p align="center">
<img width="3200" height="1268" alt="GHostREEL" src="https://github.com/user-attachments/assets/b3602386-b608-46b2-b92f-40525561c2c8" />
</p>

<p align="center">
  <b>A portable, zero-dependency Windows 11 desktop studio for local AI image and video generation.</b>
</p>

---

## What is GHostREEL?

If you have ever tried to run local AI image or video generation on Windows, you already know the drill. You spend three hours fighting Python versions, CUDA toolkits, broken dependencies, and giant spaghetti node graphs just to generate a single picture of a cat.

GHostREEL skips all of that. It is a free, open-source (MIT) Windows 11 desktop app that lets you generate images and videos directly on your own GPU with ZERO Python setup, ZERO Docker containers, and ZERO cloud subscriptions. Unzip it, double-click the exe, download a model inside the app, and start rendering. Once your models are on your drive, everything runs 100% offline.

Under the hood, it is not a toy wrapper. GHostREEL pairs a lightweight native desktop shell (Edge WebView2 talking to a local loopback FastAPI server on `127.0.0.1`) with [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) (`sd-server`) running on Vulkan by default. Before anything loads, a 3-phase **`CHECK FIT`** estimator measures your actual GPU VRAM and system RAM, then picks the safest spot on a 7-rung out-of-memory fallback ladder so models adapt cleanly to your hardware instead of immediately crashing your machine.

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="assets/ghostreel_ss1.png" alt="GHostREEL Screenshot 1" width="100%"></td>
    <td width="50%"><img src="assets/ghostreel_ss2.png" alt="GHostREEL Screenshot 2" width="100%"></td>
  </tr>
  <tr>
    <td width="50%"><img src="assets/ghostreel_ss3.jpg" alt="GHostREEL Screenshot 3" width="100%"></td>
    <td width="50%"><img src="assets/ghostreel_ss4.png" alt="GHostREEL Screenshot 4" width="100%"></td>
  </tr>
</table>

## What You Actually Get

Everything ships inside one portable Windows folder with the pinned Vulkan `sd-server` engine and an LGPL-clean FFmpeg build already staged for you. Open the **Models** tab and you get one-click, resumable downloads with full SHA-256 verification and automatic shared-encoder deduplication (so you are not wasting gigabytes downloading the exact same text encoder twice).

The built-in catalog covers both fast images and local silent video: **Z-Image-Turbo** (INT8 and Q4_K_M), **Wan 2.2 TI2V-5B** (FP16 and Q4_K_M, tuned to a balanced 25-step default so you are not waiting all night for a test clip), **Wan 2.2 A14B MoE** (Q4_K_M paired with a 4-step LoRA), **Qwen-Image-2.1 Turbo** (Research / Non-Commercial), and **Qwen-Image-2512** (Apache 2.0).

Generated videos are remuxed locally using an LGPL-clean FFmpeg build (`h264_mf` with `libopenh264` fallback and `+faststart`, zero GPL encoders), which means your clips play natively right inside the Studio preview and Gallery without needing an external media player. The built-in Gallery lets you inspect renders in a lightbox, download or delete files, pick any custom save directory through a native Windows folder picker in Settings, or jump straight to your output folder in Windows Explorer.

The interface sticks to a clean, high-contrast monochrome design in both **Dark** and **Light** modes with crisp inline SVG icons, plus built-in **Help** (`?`) and **Info** (`i`) modals so regular people can actually tell what Steps, CFG, Seeds, and Rungs do without googling a wiki. When you are done rendering and want your graphics card back, hit **Release VRAM** in the sidebar (or let the configurable idle auto-unload handle it). GHostREEL also supports loopback suite handoff endpoints (`/v1/status`, `/v1/unload`, `/internal/release-vram`) and uses Windows Job Object teardown so you are never left with a zombie `sd-server.exe` chewing up your VRAM in the background.

## Quick Start (Windows Portable Release)

Grab **`GHoStReel-v0.1.0-win64-portable.zip`** from [GitHub Releases](https://github.com/realkellyspear/GHostREEL/releases) and extract it somewhere with normal write permissions (skip `Program Files`). Double-click **`GHoStReel.exe`** to launch. Head to **Models** in the sidebar, download a bundle that fits your GPU, switch back to **Studio**, type a prompt, and hit **Generate**.

> **Tip:** App settings, engine packs, and logs live in `%LOCALAPPDATA%\GHoStReel` (or wherever you point `GHOST_REEL_DATA_DIR`), and all generated media goes straight to whatever **Output Folder** you set in Settings.

## Running from Source

If you want to hack on the code, build it yourself, or run the tests, you will need Windows 11 (x64) with the Microsoft Edge WebView2 Runtime and Python 3.11+.

Install the dependencies and launch the app directly from PowerShell:

```powershell
pip install -r requirements.txt
# Optional for running build_reel.py and the full test suite:
pip install pillow httpx

python ghost_reel.py
```

To run the full unit test suite:

```powershell
python -m unittest discover -s tests -v
```

To stage the pinned Vulkan `sd-server.exe` and verified LGPL FFmpeg shared build, compile `dist/GHoStReel/GHoStReel.exe`, and package `release/GHoStReel-v0.1.0-win64-portable.zip` with its SHA-256 checksum manifest:

```powershell
python build_reel.py
python package_release.py
```

## License & Third-Party Notices

**GHostREEL** is released under the **MIT License** (see [`LICENSE`](LICENSE)). Third-party components, including **`stable-diffusion.cpp`** (MIT) and **FFmpeg** (Windows **LGPL-2.1+** shared build compiled without `--enable-gpl` and with zero `libx264`/`libx265` encoders), are documented in [`THIRD_PARTY_LICENSES.txt`](THIRD_PARTY_LICENSES.txt). Any AI model weights you download carry their own upstream licenses, which are displayed as badges right inside the app and saved alongside the bundles where required.

## Publisher & Contact

Built and published by [**Wilde Mind Press**](https://www.wildemindpress.com). If you run into a weird GPU edge case, break something fun, or just want to say hi, open an issue right here at [github.com/realkellyspear/GHostREEL](https://github.com/realkellyspear/GHostREEL) or email [info@wildemindpress.com](mailto:info@wildemindpress.com).
