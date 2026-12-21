# SPDX-License-Identifier: MIT
"""LGPL-clean FFmpeg remuxer targeting Edge WebView2-compatible H.264/AAC MP4.

Uses Windows Media Foundation (-c:v h264_mf) with automatic fallback to
libopenh264, native AAC audio (-c:a aac -b:a 192k), and +faststart.
GPL encoders (libx264, libx265) are explicitly forbidden.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import List, Optional

from reel.job_object import CREATE_NO_WINDOW
from reel import paths as reel_paths

FORBIDDEN_ENCODERS = frozenset({"libx264", "libx265"})
SUPPORTED_ENCODERS = ("h264_mf", "libopenh264")


class RemuxError(RuntimeError):
    """Raised when FFmpeg is missing or video remuxing fails on all LGPL encoders."""


@dataclass(frozen=True)
class RemuxResult:
    """Result metadata returned after remuxing or validating a video file."""

    output_path: Path
    encoder_used: str
    fallback_used: bool
    command: List[str]
    elapsed_sec: float
    remuxed: bool


def build_remux_command(
    ffmpeg_exe: Path | str,
    input_path: Path | str,
    output_path: Path | str,
    *,
    video_encoder: str = "h264_mf",
    has_audio: bool = True,
) -> List[str]:
    """Build an LGPL-clean FFmpeg command line for Edge WebView2 MP4 output."""
    encoder = str(video_encoder).strip().lower()
    if encoder in FORBIDDEN_ENCODERS:
        raise ValueError(
            f"Forbidden GPL encoder '{encoder}' is disabled in GHoSt Reel. "
            f"Use one of: {', '.join(SUPPORTED_ENCODERS)}."
        )
    if encoder not in SUPPORTED_ENCODERS:
        raise ValueError(
            f"Unsupported video encoder '{encoder}'. Valid: {', '.join(SUPPORTED_ENCODERS)}."
        )

    cmd = [
        str(ffmpeg_exe),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
    ]
    if encoder == "h264_mf":
        cmd.extend(
            [
                "-c:v",
                "h264_mf",
                "-rate_control",
                "quality",
                "-quality",
                "85",
            ]
        )
    else:
        cmd.extend(
            [
                "-c:v",
                "libopenh264",
                "-b:v",
                "6M",
            ]
        )

    cmd.extend(["-pix_fmt", "yuv420p"])
    if has_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "192k"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(output_path)])
    return cmd


class VideoRemuxer:
    """Converts .avi/.webm (or non-compatible .mp4) outputs into WebView2 H.264/AAC MP4."""

    def __init__(
        self,
        ffmpeg_path: Optional[Path | str] = None,
        root_dir: Optional[Path] = None,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else reel_paths.get_data_dir()
        self._explicit_ffmpeg = Path(ffmpeg_path) if ffmpeg_path is not None else None

    def find_ffmpeg(self) -> Optional[Path]:
        if self._explicit_ffmpeg is not None:
            return self._explicit_ffmpeg if self._explicit_ffmpeg.is_file() else None

        exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        candidates = (
            self.root_dir / "engines" / "ffmpeg" / exe_name,
            self.root_dir / exe_name,
            reel_paths.get_install_dir() / "engines" / "ffmpeg" / exe_name,
            reel_paths.get_resource_dir() / "engines" / "ffmpeg" / exe_name,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        which = shutil.which("ffmpeg")
        return Path(which) if which else None

    def find_ffprobe(self, ffmpeg_exe: Optional[Path] = None) -> Optional[Path]:
        probe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
        if ffmpeg_exe is not None:
            sibling = ffmpeg_exe.parent / probe_name
            if sibling.is_file():
                return sibling
        which = shutil.which("ffprobe")
        return Path(which) if which else None

    def probe_mp4_compatible(self, mp4_path: Path) -> bool:
        """Return True only when an MP4 uses H.264 yuv420p video and optional AAC audio."""
        mp4 = Path(mp4_path)
        if not mp4.is_file():
            return False

        ffprobe = self.find_ffprobe(self.find_ffmpeg())
        if ffprobe is None:
            return False

        cmd = [
            str(ffprobe),
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt",
            "-of",
            "json",
            str(mp4),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=10,
                creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            if proc.returncode != 0:
                return False
            data = json.loads(proc.stdout or "{}")
            streams = data.get("streams") or []
            has_valid_video = False
            for stream in streams:
                stype = str(stream.get("codec_type") or "").lower()
                codec = str(stream.get("codec_name") or "").lower()
                pix_fmt = str(stream.get("pix_fmt") or "").lower()
                if stype == "video":
                    if codec != "h264" or pix_fmt != "yuv420p":
                        return False
                    has_valid_video = True
                elif stype == "audio":
                    if codec != "aac":
                        return False
            return has_valid_video
        except Exception:
            return False

    def has_audio_stream(self, video_path: Path) -> Optional[bool]:
        """Return True/False if ffprobe detects audio streams, or None if probe unavailable."""
        ffprobe = self.find_ffprobe(self.find_ffmpeg())
        if ffprobe is None:
            return None
        cmd = [
            str(ffprobe),
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(video_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=10,
                creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            if proc.returncode != 0:
                return None
            data = json.loads(proc.stdout or "{}")
            return len(data.get("streams") or []) > 0
        except Exception:
            return None

    def remux_to_mp4(
        self,
        input_path: Path | str,
        output_path: Optional[Path | str] = None,
        *,
        remove_source: bool = False,
        has_audio: Optional[bool] = None,
    ) -> RemuxResult:
        """Remux input video into MP4 trying h264_mf first, then libopenh264 fallback."""
        src = Path(input_path)
        if not src.is_file():
            raise RemuxError(f"Input video not found: {src}")

        ffmpeg_exe = self.find_ffmpeg()
        if ffmpeg_exe is None:
            raise RemuxError(
                "LGPL ffmpeg.exe was not found in engines/ffmpeg/ or on PATH."
            )

        dst = Path(output_path) if output_path is not None else src.with_suffix(".mp4")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = dst.with_name(f"{dst.stem}.tmp.mp4")

        eff_has_audio = self.has_audio_stream(src) if has_audio is None else bool(has_audio)
        if eff_has_audio is None:
            eff_has_audio = True

        errors: List[str] = []
        t0 = time.perf_counter()
        flags = CREATE_NO_WINDOW if sys.platform == "win32" else 0

        for idx, encoder in enumerate(SUPPORTED_ENCODERS):
            tmp_out.unlink(missing_ok=True)
            cmd = build_remux_command(
                ffmpeg_exe,
                src,
                tmp_out,
                video_encoder=encoder,
                has_audio=eff_has_audio,
            )
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
                creationflags=flags,
            )
            if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
                os.replace(tmp_out, dst)
                if remove_source and src.resolve() != dst.resolve():
                    src.unlink(missing_ok=True)
                elapsed = round(time.perf_counter() - t0, 3)
                final_cmd = build_remux_command(
                    ffmpeg_exe,
                    src,
                    dst,
                    video_encoder=encoder,
                    has_audio=eff_has_audio,
                )
                return RemuxResult(
                    output_path=dst,
                    encoder_used=encoder,
                    fallback_used=idx > 0,
                    command=final_cmd,
                    elapsed_sec=elapsed,
                    remuxed=True,
                )

            stderr_msg = (proc.stderr or "").strip()
            errors.append(f"{encoder} (rc={proc.returncode}): {stderr_msg or 'no output produced'}")
            tmp_out.unlink(missing_ok=True)

        raise RemuxError(
            f"Failed to remux {src.name} with LGPL encoders:\n" + "\n".join(errors)
        )

    def ensure_webview_mp4(
        self,
        input_path: Path | str,
        output_path: Optional[Path | str] = None,
        *,
        remove_source: bool = False,
    ) -> RemuxResult:
        """Fast-path native H.264/AAC MP4; otherwise remux via LGPL FFmpeg."""
        src = Path(input_path)
        if src.suffix.lower() == ".mp4" and self.probe_mp4_compatible(src):
            dst = Path(output_path) if output_path is not None else src
            if dst.resolve() != src.resolve():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                if remove_source:
                    src.unlink(missing_ok=True)
            return RemuxResult(
                output_path=dst,
                encoder_used="copy/native",
                fallback_used=False,
                command=[],
                elapsed_sec=0.0,
                remuxed=False,
            )
        return self.remux_to_mp4(src, output_path=output_path, remove_source=remove_source)
