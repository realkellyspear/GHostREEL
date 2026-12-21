# SPDX-License-Identifier: MIT
"""Three-phase sequential CHECK FIT estimator and 7-rung OOM recovery ladder."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from reel.hardware import (
    GIB,
    compute_policy_profile,
    compute_usable_vram_gib,
    probe_hardware,
)

from reel import paths as reel_paths

DEFAULT_MANIFEST_PATH = reel_paths.resolve_resource("catalog/bundles.json")

TE_ROLES = {"llm", "t5xxl", "clip_l", "clip_g"}
LORA_ROLES = {"lora", "lora_high_noise"}
VIDEO_FRAME_STEPS = (121, 81, 49)


def _snap_dim(value: int, multiple: int) -> int:
    m = max(1, int(multiple))
    return max(m, int(round(value / m)) * m)


def _snap_frames(frames: int, frame_rule: Optional[str]) -> int:
    if frames <= 1 or not frame_rule:
        return max(1, int(frames))
    step = 8 if "8n" in frame_rule else 4
    n = max(1, round((int(frames) - 1) / step))
    return n * step + 1


def _residency_alpha(fmt: str, fp8_native: bool, backend: str) -> float:
    fmt_l = str(fmt or "").lower()
    if "fp8" in fmt_l and (not fp8_native or backend == "cpu"):
        return 1.95
    return 1.05


def _latent_tokens(
    width: int,
    height: int,
    frames: int,
    vae_compression: Sequence[int],
    patch_size: Sequence[int],
) -> Tuple[int, int]:
    ct, ch, cw = (int(vae_compression[0]), int(vae_compression[1]), int(vae_compression[2]))
    pt, ps = (int(patch_size[0]), int(patch_size[1]))
    t_lat = 1 if frames <= 1 else ((frames - 1) // ct) + 1
    tok_t = max(1, t_lat // max(1, pt))
    tok_h = max(1, height // max(1, ch * ps))
    tok_w = max(1, width // max(1, cw * ps))
    return t_lat, tok_t * tok_h * tok_w


def _compute_phase_estimates(
    bundle: Dict[str, Any],
    artifacts: Dict[str, Dict[str, Any]],
    *,
    width: int,
    height: int,
    frames: int,
    cfg_scale: float,
    condition_tokens: int,
    fp8_native: bool,
    active_backend: str,
    prefix_kv_mode: str = "f16",
) -> Dict[str, Any]:
    fit_prof = bundle.get("check_fit_profile", {})
    vae_comp = fit_prof.get("vae_compression", [1, 16, 16])
    patch_size = fit_prof.get("patch_size", [1, 1])
    hidden_dim = int(fit_prof.get("hidden_dim", 3072))
    dit_layers = max(1, int(fit_prof.get("dit_layers", 30)))
    is_video = bundle.get("modality") == "video"

    components: Dict[str, str] = bundle.get("components", {})

    w_te = 0.0
    w_dit_active = 0.0
    w_dit_all = 0.0
    w_lora_active = 0.0
    w_vae = 0.0

    for slot, artifact_id in components.items():
        art = artifacts[artifact_id]
        alpha = _residency_alpha(str(art.get("format", "")), fp8_native, active_backend)
        w_gib = alpha * (int(art["size_bytes"]) / GIB)
        if slot in TE_ROLES:
            w_te += w_gib
        elif slot == "diffusion_model":
            w_dit_active += w_gib
            w_dit_all += w_gib
        elif slot == "high_noise_diffusion_model":
            # MoE swaps experts across boundary timestep; never resident simultaneously.
            w_dit_all += w_gib
        elif slot == "lora":
            w_lora_active += w_gib
        elif slot == "lora_high_noise":
            pass
        elif slot in {"vae", "audio_vae"}:
            w_vae += w_gib

    b_cfg = 2 if cfg_scale > 1.0 else 1
    t_lat, token_count = _latent_tokens(width, height, frames, vae_comp, patch_size)

    kv_per_4k_f16 = float(fit_prof.get("prefix_kv_per_4k_f16_gib") or 0.0)
    kv_scale = {"f32": 2.0, "f16": 1.0, "q8_0": 1.0625 / 2.0, "q4_0": 0.5625 / 2.0}.get(
        prefix_kv_mode, 1.0
    )
    prefix_kv_gib = (
        kv_per_4k_f16 * (condition_tokens / 4096.0) * b_cfg * kv_scale
        if kv_per_4k_f16 > 0.0
        else 0.0
    )

    act_dit_fa = (
        (b_cfg * token_count * hidden_dim * 14 * 2) / GIB
        + 0.50
        + prefix_kv_gib
    )
    act_te = 0.35
    act_vae_tiled = 1.75 if is_video else 0.45

    phase1_te_gib = w_te + act_te
    phase2_dit_gib = w_dit_active + w_lora_active + act_dit_fa
    phase3_vae_gib = w_vae + act_vae_tiled
    peak_seq_gib = max(phase1_te_gib, phase2_dit_gib, phase3_vae_gib)

    # Segmented block streaming floor (non-block embeddings + 1 active + 1 prefetched block)
    dit_stream_floor_gib = (
        0.12 * w_dit_active + (2.0 / dit_layers) * w_dit_active + act_dit_fa
    )

    # System RAM peak under sd.cpp mmap streaming (AGENTS.md / blueprint formula)
    ram_peak_gib = max(1.15 * w_te, w_dit_active) + w_vae + 2.0

    return {
        "width": width,
        "height": height,
        "video_frames": frames,
        "latent_frames": t_lat,
        "latent_tokens": token_count,
        "cfg_batch": b_cfg,
        "prefix_kv_mode": prefix_kv_mode,
        "prefix_kv_gib": round(prefix_kv_gib, 3),
        "weights_gib": {
            "text_encoder": round(w_te, 2),
            "dit_active": round(w_dit_active, 2),
            "dit_all_experts": round(w_dit_all, 2),
            "lora_active": round(w_lora_active, 2),
            "vae": round(w_vae, 2),
        },
        "phase1_te_gib": round(phase1_te_gib, 2),
        "phase2_dit_gib": round(phase2_dit_gib, 2),
        "phase3_vae_gib": round(phase3_vae_gib, 2),
        "act_dit_fa_gib": round(act_dit_fa, 2),
        "act_vae_tiled_gib": round(act_vae_tiled, 2),
        "dit_stream_floor_gib": round(dit_stream_floor_gib, 2),
        "peak_seq_gib": round(peak_seq_gib, 2),
        "ram_peak_gib": round(ram_peak_gib, 2),
    }


def _video_stepdown(
    width: int,
    height: int,
    frames: int,
    constraints: Dict[str, Any],
) -> Tuple[int, int, int, str]:
    dim_mult = int(constraints.get("dim_multiple") or 16)
    frame_rule = constraints.get("frame_rule")
    new_frames = frames
    for candidate in VIDEO_FRAME_STEPS:
        if frames > candidate:
            new_frames = _snap_frames(candidate, frame_rule)
            break

    new_w, new_h = width, height
    if new_frames == frames and max(width, height) > 832:
        new_w = _snap_dim(832, dim_mult)
        new_h = _snap_dim(480, dim_mult)
    elif max(width, height) >= 1200 and new_frames >= 81:
        new_w = _snap_dim(832, dim_mult)
        new_h = _snap_dim(480, dim_mult)

    parts = []
    if new_frames != frames:
        parts.append(f"frames {frames}→{new_frames}")
    if (new_w, new_h) != (width, height):
        parts.append(f"resolution {width}×{height}→{new_w}×{new_h}")
    if not parts:
        parts.append(f"kept aligned {new_w}×{new_h} @ {new_frames}f")
    toast = "Auto-adjusted to fit VRAM: " + ", ".join(parts) + "."
    return new_w, new_h, new_frames, toast


def _merge_backend_flag(flags: List[str], assignment: str) -> List[str]:
    """Merge a module=device assignment into a single comma-separated --backend flag."""
    result = list(flags)
    for idx in range(len(result) - 1):
        if result[idx] == "--backend":
            existing = [p.strip() for p in result[idx + 1].split(",") if p.strip()]
            if assignment not in existing:
                existing.append(assignment)
            result[idx + 1] = ",".join(existing)
            return result
    result.extend(["--backend", assignment])
    return result


def build_load_attempts(
    bundle: Dict[str, Any],
    artifacts: Dict[str, Dict[str, Any]],
    hw_info: Dict[str, Any],
    *,
    width: int,
    height: int,
    video_frames: int,
    cfg_scale: float,
    condition_tokens: int = 1024,
    active_backend: str = "vulkan",
    available_local_bundles: Optional[Set[str]] = None,
    tae_available: bool = False,
    tae_path: Optional[str] = None,
    model_on_ssd: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build the 7-rung OOM recovery ladder (Rung 0 through Rung 6)."""
    primary = hw_info.get("primary_gpu")
    ram = hw_info.get("ram", {})
    avail_ram_gib = float(ram.get("avail_gib") or 0.0)
    is_igpu = bool(primary and primary.get("is_igpu") and not primary.get("is_high_mem_apu"))
    usable_vram_gib = (
        compute_usable_vram_gib(primary, avail_ram_gib) if primary is not None else 0.0
    )
    if primary is not None and "usable_vram_gib" in primary and not is_igpu:
        usable_vram_gib = float(primary["usable_vram_gib"])
    live_free_gib = (
        float(primary.get("free_vram_gib", primary.get("dedicated_vram_gib", 0.0)))
        if primary is not None
        else 0.0
    )

    profile = compute_policy_profile(primary, active_backend=active_backend)
    fp8_native = bool(profile.get("fp8_native"))
    base_flags = list(profile.get("auto_flags") or ["--attn-type", "auto"])
    base_env = dict(profile.get("auto_env") or {})
    is_video = bundle.get("modality") == "video"
    has_prefix_kv = float(bundle.get("check_fit_profile", {}).get("prefix_kv_per_4k_f16_gib") or 0.0) > 0.0
    local_set = set(available_local_bundles or ())
    downgrade_id = bundle.get("downgrade_bundle_id")

    # Video jobs ALWAYS force spatial and temporal VAE tiling on Windows 11.
    video_tiling_flags = (
        [
            "--vae-tiling",
            "--temporal-tiling",
            "--vae-tile-size",
            "256x256",
            "--extra-tiling-args",
            "temporal_tile_frames=4,temporal_decode_frames=1",
        ]
        if is_video
        else []
    )

    p0 = _compute_phase_estimates(
        bundle,
        artifacts,
        width=width,
        height=height,
        frames=video_frames,
        cfg_scale=cfg_scale,
        condition_tokens=condition_tokens,
        fp8_native=fp8_native,
        active_backend=active_backend,
        prefix_kv_mode="f16",
    )

    # Hard cap strictly below live dedicated free VRAM (leaving >= 1.0 GiB WDDM buffer).
    if is_igpu:
        shared_gib = float(primary.get("shared_system_gib") or 0.0) if primary else 0.0
        max_vram_cap = round(max(1.0, 0.75 * shared_gib - 0.65), 1)
    else:
        max_vram_cap = round(max(1.0, min(usable_vram_gib, live_free_gib - 1.0)), 1)

    attempts: List[Dict[str, Any]] = []

    # Rung 0 — Full GPU Sequential Fast Path
    r0_flags = [*base_flags, "--auto-fit", "on", "--conv-direct", "auto", *video_tiling_flags]
    r0_fits = p0["peak_seq_gib"] <= usable_vram_gib
    attempts.append(
        {
            "rung": 0,
            "name": "Full GPU Sequential Fast Path",
            "cli_flags": r0_flags,
            "env": base_env,
            "available": True,
            "skip_reason": None,
            "peak_vram_gib": p0["peak_seq_gib"],
            "ram_peak_gib": p0["ram_peak_gib"],
            "fits_vram": r0_fits,
            "fits_ram": True,
            "warnings": [],
            "ui_toast": None,
            "reason": None,
        }
    )

    # Rung 1 — Zero-Quality-Loss Relief (CPU text encoder, tiled VAE, quantized prefix KV)
    p1 = _compute_phase_estimates(
        bundle,
        artifacts,
        width=width,
        height=height,
        frames=video_frames,
        cfg_scale=cfg_scale,
        condition_tokens=condition_tokens,
        fp8_native=fp8_native,
        active_backend=active_backend,
        prefix_kv_mode="q8_0" if has_prefix_kv else "f16",
    )
    r1_peak = max(p1["phase2_dit_gib"], p1["phase3_vae_gib"])
    r1_flags = [
        *base_flags,
        "--backend",
        "te=cpu",
        "--vae-tiling",
        "--vae-tile-size",
        "256x256",
    ]
    if is_video:
        r1_flags.extend(
            [
                "--temporal-tiling",
                "--extra-tiling-args",
                "temporal_tile_frames=4,temporal_decode_frames=1",
            ]
        )
    if has_prefix_kv:
        r1_flags.extend(["--model-args", "qwen_image_2_1_prefix_cache_type=q8_0"])
    attempts.append(
        {
            "rung": 1,
            "name": "Zero-Quality-Loss VRAM Relief",
            "cli_flags": r1_flags,
            "env": base_env,
            "available": True,
            "skip_reason": None,
            "peak_vram_gib": round(r1_peak, 2),
            "ram_peak_gib": p1["ram_peak_gib"],
            "fits_vram": r1_peak <= usable_vram_gib,
            "fits_ram": avail_ram_gib >= p1["weights_gib"]["text_encoder"] + 2.0,
            "warnings": [],
            "ui_toast": None,
            "reason": "Moved text encoder to CPU RAM and forced tiled VAE decoding.",
        }
    )

    # Rung 2 — Async Block Streaming with Hard VRAM Cap
    r2_peak = max(p1["dit_stream_floor_gib"], p1["phase3_vae_gib"])
    r2_flags = [
        *r1_flags,
        "--offload-to-cpu",
        "--max-vram",
        f"{max_vram_cap:.1f}",
    ]
    r2_ram_ok = avail_ram_gib >= p1["ram_peak_gib"] + 2.0 and avail_ram_gib >= 6.0
    r2_warnings: List[str] = []
    if not r2_ram_ok:
        r2_warnings.append(
            f"Low available RAM ({avail_ram_gib:.1f} GiB vs ~{p1['ram_peak_gib']:.1f} GiB offload peak); Rung 4 disk streaming recommended."
        )
    attempts.append(
        {
            "rung": 2,
            "name": "Async Block Streaming",
            "cli_flags": r2_flags,
            "env": base_env,
            "available": True,
            "skip_reason": None,
            "max_vram_cap_gib": max_vram_cap,
            "peak_vram_gib": round(r2_peak, 2),
            "ram_peak_gib": p1["ram_peak_gib"],
            "fits_vram": r2_peak <= usable_vram_gib,
            "fits_ram": r2_ram_ok,
            "warnings": r2_warnings,
            "ui_toast": None,
            "reason": f"Enabled block streaming with hard --max-vram {max_vram_cap:.1f} GiB cap.",
        }
    )

    # Rung 3 — Tiny AutoEncoder or CPU VAE Decode
    r3_warnings: List[str] = []
    if tae_available and tae_path:
        r3_flags = [*r2_flags, "--tae", str(tae_path)]
        r3_peak = max(p1["dit_stream_floor_gib"], 0.65)
        r3_reason = "Swapped VAE decoder to matching Tiny AutoEncoder."
    else:
        r3_flags = _merge_backend_flag(r2_flags, "vae=cpu")
        r3_peak = p1["dit_stream_floor_gib"]
        r3_reason = "Offloaded tiled VAE decoding to CPU RAM."
        if is_video:
            r3_warnings.append(
                "CPU decoding 3D video latents is very slow (can exceed 25 minutes)."
            )
    attempts.append(
        {
            "rung": 3,
            "name": "Tiny AutoEncoder / CPU VAE",
            "cli_flags": r3_flags,
            "env": base_env,
            "available": True,
            "skip_reason": None,
            "peak_vram_gib": round(r3_peak, 2),
            "ram_peak_gib": p1["ram_peak_gib"],
            "fits_vram": r3_peak <= usable_vram_gib,
            "fits_ram": r2_ram_ok,
            "warnings": r3_warnings,
            "ui_toast": None,
            "reason": r3_reason,
        }
    )

    # Rung 4 — NVMe Disk Parameter Streaming
    # Preserve GPU tiled VAE whenever phase3_vae_gib fits usable VRAM (branch from Rung 2).
    gpu_tiled_vae_fits = p1["phase3_vae_gib"] <= usable_vram_gib
    r4_base_flags = r2_flags if gpu_tiled_vae_fits else r3_flags
    r4_peak = r2_peak if gpu_tiled_vae_fits else r3_peak
    r4_triggered = not r2_ram_ok
    r4_warnings: List[str] = []
    if not model_on_ssd:
        r4_warnings.append(
            "Model directory appears to be on a mechanical HDD; disk streaming will be slow."
        )
    r4_flags = [*r4_base_flags, "--params-backend", "disk"]
    attempts.append(
        {
            "rung": 4,
            "name": "NVMe Disk Parameter Streaming",
            "cli_flags": r4_flags,
            "env": base_env,
            "available": True,
            "skip_reason": None,
            "preserves_gpu_vae": gpu_tiled_vae_fits,
            "triggered_by_low_ram": r4_triggered,
            "peak_vram_gib": round(r4_peak, 2),
            "ram_peak_gib": round(min(p1["ram_peak_gib"], 6.0), 2),
            "fits_vram": r4_peak <= usable_vram_gib,
            "fits_ram": True,
            "warnings": r4_warnings,
            "ui_toast": None,
            "reason": (
                "Streaming tensors from storage (--params-backend disk) while keeping tiled VAE on GPU."
                if gpu_tiled_vae_fits
                else "Streaming tensors directly from storage (--params-backend disk) to prevent pagefile thrashing."
            ),
        }
    )

    # Rung 5 — Local Quantization Downgrade
    has_local_downgrade = bool(downgrade_id and downgrade_id in local_set)
    if has_local_downgrade:
        r5_skip_reason: Optional[str] = None
        r5_reason = f"Downgrade to locally installed '{downgrade_id}'."
    elif downgrade_id:
        r5_skip_reason = f"Lighter variant '{downgrade_id}' is not downloaded locally."
        r5_reason = f"Prompt user to download lighter variant '{downgrade_id}'."
    else:
        r5_skip_reason = "No lighter quantization variant defined for this bundle."
        r5_reason = "No lighter variant available."

    attempts.append(
        {
            "rung": 5,
            "name": "Local Quantization Downgrade",
            "cli_flags": list(r2_flags),
            "env": base_env,
            "available": has_local_downgrade,
            "skip_reason": r5_skip_reason,
            "downgrade_bundle_id": downgrade_id,
            "local_downgrade_available": has_local_downgrade,
            "download_suggestion": downgrade_id if (downgrade_id and not has_local_downgrade) else None,
            "peak_vram_gib": round(r4_peak, 2),
            "ram_peak_gib": round(min(p1["ram_peak_gib"], 6.0), 2),
            "fits_vram": True,
            "fits_ram": True,
            "warnings": [] if downgrade_id else [r5_skip_reason or ""],
            "ui_toast": (
                f"Switched to lighter local model '{downgrade_id}' for smoother playback."
                if has_local_downgrade
                else None
            ),
            "reason": r5_reason,
        }
    )

    # Rung 6 — Controlled Workload Step-Down
    if is_video:
        sd_w, sd_h, sd_f, toast = _video_stepdown(
            width, height, video_frames, bundle.get("execution", {}).get("constraints", {})
        )
    else:
        sd_w = _snap_dim(min(width, 768), int(bundle.get("execution", {}).get("constraints", {}).get("dim_multiple") or 16))
        sd_h = _snap_dim(min(height, 768), int(bundle.get("execution", {}).get("constraints", {}).get("dim_multiple") or 16))
        sd_f = 1
        toast = f"Auto-adjusted to fit VRAM: resolution {width}×{height}→{sd_w}×{sd_h}."

    p6 = _compute_phase_estimates(
        bundle,
        artifacts,
        width=sd_w,
        height=sd_h,
        frames=sd_f,
        cfg_scale=cfg_scale,
        condition_tokens=condition_tokens,
        fp8_native=fp8_native,
        active_backend=active_backend,
        prefix_kv_mode="q4_0" if has_prefix_kv else "f16",
    )
    r6_flags = list(r4_flags)
    if has_prefix_kv:
        r6_flags = [
            "qwen_image_2_1_prefix_cache_type=q4_0"
            if item == "qwen_image_2_1_prefix_cache_type=q8_0"
            else item
            for item in r6_flags
        ]
    r6_peak = max(p6["dit_stream_floor_gib"], 0.65 if (tae_available and tae_path) else p6["act_vae_tiled_gib"])
    attempts.append(
        {
            "rung": 6,
            "name": "Controlled Workload Step-Down",
            "cli_flags": r6_flags,
            "env": base_env,
            "available": True,
            "skip_reason": None,
            "adjusted_width": sd_w,
            "adjusted_height": sd_h,
            "adjusted_video_frames": sd_f,
            "peak_vram_gib": round(r6_peak, 2),
            "ram_peak_gib": round(min(p6["ram_peak_gib"], 6.0), 2),
            "fits_vram": r6_peak <= max(usable_vram_gib, 0.5),
            "fits_ram": True,
            "warnings": [toast],
            "ui_toast": toast,
            "reason": toast,
        }
    )

    return attempts, p0


_build_load_attempts = build_load_attempts


def estimate_check_fit(
    bundle: Dict[str, Any],
    artifacts: Dict[str, Dict[str, Any]],
    hw_info: Dict[str, Any],
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    video_frames: Optional[int] = None,
    cfg_scale: Optional[float] = None,
    condition_tokens: int = 1024,
    active_backend: str = "vulkan",
    available_local_bundles: Optional[Set[str]] = None,
    tae_available: bool = False,
    tae_path: Optional[str] = None,
    model_on_ssd: bool = True,
) -> Dict[str, Any]:
    """Run full 3-phase CHECK FIT analysis and recommend the lowest safe rung."""
    defaults = bundle.get("execution", {}).get("defaults", {})
    eff_w = int(width if width is not None else defaults.get("width", 1024))
    eff_h = int(height if height is not None else defaults.get("height", 1024))
    eff_f = int(video_frames if video_frames is not None else defaults.get("video_frames", 1))
    eff_cfg = float(cfg_scale if cfg_scale is not None else defaults.get("cfg_scale", 1.0))

    primary = hw_info.get("primary_gpu")
    ram = hw_info.get("ram", {})
    avail_ram_gib = float(ram.get("avail_gib") or 0.0)
    usable_vram_gib = (
        compute_usable_vram_gib(primary, avail_ram_gib) if primary is not None else 0.0
    )
    if primary is not None and "usable_vram_gib" in primary and not (
        primary.get("is_igpu") and not primary.get("is_high_mem_apu")
    ):
        usable_vram_gib = float(primary["usable_vram_gib"])

    attempts, base_phases = build_load_attempts(
        bundle,
        artifacts,
        hw_info,
        width=eff_w,
        height=eff_h,
        video_frames=eff_f,
        cfg_scale=eff_cfg,
        condition_tokens=condition_tokens,
        active_backend=active_backend,
        available_local_bundles=available_local_bundles,
        tae_available=tae_available,
        tae_path=tae_path,
        model_on_ssd=model_on_ssd,
    )

    # Pick lowest runnable rung fitting BOTH VRAM and System RAM.
    recommended = attempts[-1]
    for candidate in attempts:
        if candidate["available"] and candidate["fits_vram"] and candidate["fits_ram"]:
            recommended = candidate
            break

    rec_rung = int(recommended["rung"])
    if rec_rung == 0:
        fit_status = "optimal"
    elif rec_rung in (1, 2):
        fit_status = "fits_with_offload"
    elif rec_rung in (3, 4, 5):
        fit_status = "tight_fallback"
    else:
        fit_status = "step_down_required"

    profile = compute_policy_profile(primary, active_backend=active_backend)
    hw_warnings: List[str] = []
    if primary and primary.get("is_igpu") and bundle.get("modality") == "video":
        hw_warnings.append("Video generation on an integrated GPU will be very slow.")

    total_ram_gib = float(ram.get("total_gib") or 0.0)
    min_sys_ram_gib = float(
        bundle.get("hardware_requirements", {}).get("min_system_ram_gib") or 0.0
    )
    if min_sys_ram_gib > 0.0 and total_ram_gib > 0.0 and total_ram_gib < min_sys_ram_gib * 0.90:
        hw_warnings.append(
            f"Installed RAM ({total_ram_gib:.1f} GiB) is below recommended {min_sys_ram_gib:.0f} GiB hardware floor."
        )
    if avail_ram_gib < base_phases["ram_peak_gib"] + 2.0:
        hw_warnings.append(
            f"Available RAM ({avail_ram_gib:.1f} GiB) is close to offload peak (~{base_phases['ram_peak_gib']:.1f} GiB); disk streaming may activate."
        )

    attempt_summary = [
        {
            "rung": a["rung"],
            "name": a["name"],
            "peak_vram_gib": a["peak_vram_gib"],
            "fits_vram": a["fits_vram"],
            "fits_ram": a["fits_ram"],
            "available": a["available"],
            "skip_reason": a["skip_reason"],
        }
        for a in attempts
    ]

    return {
        "bundle_id": bundle["id"],
        "display_name": bundle["display_name"],
        "modality": bundle["modality"],
        "active_backend": active_backend,
        "license_badge": bundle.get("license_policy", {}).get("badge", ""),
        "fit_status": fit_status,
        "recommended_rung": rec_rung,
        "recommended_name": recommended["name"],
        "recommended_flags": recommended["cli_flags"],
        "usable_vram_gib": round(usable_vram_gib, 2),
        "avail_ram_gib": round(avail_ram_gib, 2),
        "total_ram_gib": round(total_ram_gib, 2),
        "phases": base_phases,
        "ram_guard": {
            "ram_peak_gib": base_phases["ram_peak_gib"],
            "avail_ram_gib": round(avail_ram_gib, 2),
            "total_ram_gib": round(total_ram_gib, 2),
            "disk_streaming_required": bool(attempts[4]["triggered_by_low_ram"]),
        },
        "hidden_quants": profile.get("hidden_quants", []),
        "hardware_warnings": hw_warnings,
        "attempt_summary": attempt_summary,
        "attempts": attempts,
    }


def filter_catalog_for_hardware(
    manifest: Dict[str, Any],
    hw_info: Dict[str, Any],
    *,
    active_backend: str = "vulkan",
    available_local_bundles: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Return dropdown-ready bundle summaries enriched with CHECK FIT badges."""
    artifacts = manifest.get("artifacts", {})
    items: List[Dict[str, Any]] = []
    for bundle in manifest.get("bundles", []):
        report = estimate_check_fit(
            bundle,
            artifacts,
            hw_info,
            active_backend=active_backend,
            available_local_bundles=available_local_bundles,
        )
        items.append(
            {
                "id": bundle["id"],
                "display_name": bundle["display_name"],
                "family": bundle.get("family"),
                "quant_tier": bundle.get("quant_tier"),
                "modality": bundle.get("modality"),
                "catalog_tier": bundle.get("catalog_tier"),
                "license_badge": report["license_badge"],
                "fit_status": report["fit_status"],
                "recommended_rung": report["recommended_rung"],
                "peak_seq_gib": report["phases"]["peak_seq_gib"],
                "warnings": report["hardware_warnings"],
            }
        )
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="GHoSt Reel 3-Phase CHECK FIT analyzer")
    parser.add_argument("--bundle", required=True, help="Bundle ID from catalog/bundles.json")
    parser.add_argument("--backend", default="vulkan", help="Active backend (vulkan, cuda12, rocm10, cpu)")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST_PATH), help="Path to bundles.json")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    bundle = next((b for b in manifest.get("bundles", []) if b["id"] == args.bundle), None)
    if bundle is None:
        raise SystemExit(f"Unknown bundle ID: {args.bundle}")

    hw = probe_hardware(active_backend=args.backend)
    report = estimate_check_fit(
        bundle,
        manifest.get("artifacts", {}),
        hw,
        active_backend=args.backend,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
