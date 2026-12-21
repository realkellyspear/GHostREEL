# SPDX-License-Identifier: MIT
"""Milestone 2 tests: bundles manifest, bundle store, and 3-phase CHECK FIT."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reel import bundle_store, check_fit, hardware

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _make_hw_info(
    *,
    name: str,
    vendor: str,
    total_gib: float,
    free_gib: float,
    avail_ram_gib: float,
    sm_major: int | None = None,
    sm_minor: int | None = None,
    is_igpu: bool = False,
    shared_gib: float = 0.0,
) -> dict:
    gpu: dict = {
        "name": name,
        "vendor": vendor,
        "dedicated_vram_gib": total_gib,
        "free_vram_gib": free_gib,
        "shared_system_gib": shared_gib,
        "is_igpu": is_igpu,
        "is_high_mem_apu": False,
        "compute_major": sm_major,
        "compute_minor": sm_minor,
        "driver_version_float": 617.42 if vendor == "nvidia" else None,
    }
    gpu["usable_vram_gib"] = hardware.compute_usable_vram_gib(gpu, avail_ram_gib)
    return {
        "platform": "win32",
        "ram": {"total_gib": max(avail_ram_gib, 16.0), "avail_gib": avail_ram_gib},
        "primary_gpu": gpu,
        "gpus": [gpu],
    }


class TestManifestIntegrity(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = json.loads(
            (ROOT / "catalog" / "bundles.json").read_text(encoding="utf-8")
        )
        self.artifacts = self.manifest["artifacts"]
        self.bundles = {b["id"]: b for b in self.manifest["bundles"]}

    def test_all_artifacts_have_real_lfs_digests(self) -> None:
        self.assertEqual(len(self.artifacts), 23)
        for art_id, art in self.artifacts.items():
            with self.subTest(artifact=art_id):
                self.assertGreater(int(art["size_bytes"]), 100_000_000)
                self.assertRegex(art["sha256"], SHA256_RE)
                self.assertNotIn("placeholder", art["sha256"].lower())
                self.assertTrue(art["sources"])
                self.assertTrue(art["sources"][0]["url"].startswith("https://huggingface.co/"))

    def test_required_bundles_vae_and_license_mappings(self) -> None:
        # Wan 2.2 TI2V-5B -> wan2.2_vae.safetensors; Wan 2.2 A14B -> wan_2.1_vae.safetensors
        ti2v_vae_id = self.bundles["wan22-ti2v-5b-fp16"]["components"]["vae"]
        a14b_vae_id = self.bundles["wan22-a14b-q4km"]["components"]["vae"]
        self.assertEqual(self.artifacts[ti2v_vae_id]["filename"], "wan2.2_vae.safetensors")
        self.assertEqual(self.artifacts[a14b_vae_id]["filename"], "wan_2.1_vae.safetensors")

        # Qwen-Image-2.1 badged Research / Non-Commercial with auto-written notices
        qwen21 = self.bundles["qwen-image-21-turbo-int8"]["license_policy"]
        self.assertEqual(qwen21["badge"], "Research / Non-Commercial")
        self.assertTrue(qwen21["requires_notice_file"])
        self.assertTrue(qwen21["license_text"])
        self.assertTrue(qwen21["notice_text"])

        # Qwen-Image-2512 Apache 2.0 commercial option
        qwen2512 = self.bundles["qwen-image-2512-q4km"]["license_policy"]
        self.assertEqual(qwen2512["license_id"], "apache-2.0")
        self.assertEqual(qwen2512["commercial_status"], "unrestricted")

        # Shared artifacts deduplicated across bundles
        self.assertEqual(
            self.bundles["z-image-turbo-int8"]["components"]["vae"],
            self.bundles["z-image-turbo-q4km"]["components"]["vae"],
        )
        self.assertEqual(
            self.bundles["wan22-ti2v-5b-fp16"]["components"]["t5xxl"],
            self.bundles["wan22-a14b-q4km"]["components"]["t5xxl"],
        )


class TestBundleStore(unittest.TestCase):
    def test_suite_registry_preserves_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "suite_paths.json"
            original = {
                "model_dirs": [r"C:\models\a", r"D:\models\b"],
                "custom_flag": True,
                "nested": {"x": 42},
            }
            reg.write_text(json.dumps(original), encoding="utf-8")

            media_root = Path(tmp) / "reel_media"
            bundle_store.set_media_root(media_root, registry_path=reg)
            saved = bundle_store.load_suite_registry(reg)
            self.assertEqual(saved["model_dirs"], original["model_dirs"])
            self.assertEqual(saved["custom_flag"], True)
            self.assertEqual(saved["nested"], {"x": 42})
            self.assertEqual(saved["media_root"], str(media_root))
            self.assertIn(str(media_root), saved["media_dirs"])

    def test_disk_space_guard_os_and_non_os_drive(self) -> None:
        os_target = Path(os.environ.get("SystemDrive", "C:") + "\\ghost_reel_test")
        missing = 10 * bundle_store.GIB
        needed = int(missing * 1.15) + 15 * bundle_store.GIB  # 26.5 GiB

        with self.assertRaises(bundle_store.DiskSpaceError):
            bundle_store.check_disk_space(
                os_target,
                missing,
                disk_usage_fn=lambda _p: SimpleNamespace(free=needed - 1),
            )
        ok_res = bundle_store.check_disk_space(
            os_target,
            missing,
            disk_usage_fn=lambda _p: SimpleNamespace(free=needed + 1024),
        )
        self.assertTrue(ok_res["ok"])
        self.assertTrue(ok_res["is_os_drive"])

    def test_resumable_range_download_sha256_mismatch_and_notices(self) -> None:
        payload = b"GHostReeL!" * 2048  # 20,480 bytes
        good_sha = hashlib.sha256(payload).hexdigest()
        bad_sha = "0" * 64
        range_headers_seen: list[str] = []

        class _RangeHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    range_headers_seen.append(rng)
                    start = int(rng.split("=", 1)[1].split("-", 1)[0])
                    chunk = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                manifest = {
                    "schema_version": "2.0.0",
                    "artifacts": {
                        "art_good": {
                            "role": "diffusion_model",
                            "sdcpp_subdir": "diffusion_models",
                            "filename": "good.bin",
                            "format": "gguf_q4_k_m",
                            "size_bytes": len(payload),
                            "sha256": good_sha,
                            "license_id": "qwen-research-2026",
                            "sources": [{"url": f"http://127.0.0.1:{port}/good.bin", "priority": 1}],
                        },
                        "art_bad": {
                            "role": "vae",
                            "sdcpp_subdir": "vae",
                            "filename": "bad.bin",
                            "format": "safetensors",
                            "size_bytes": len(payload),
                            "sha256": bad_sha,
                            "license_id": "apache-2.0",
                            "sources": [{"url": f"http://127.0.0.1:{port}/bad.bin", "priority": 1}],
                        },
                    },
                    "bundles": [
                        {
                            "id": "test-bundle",
                            "display_name": "Test Bundle",
                            "components": {"diffusion_model": "art_good"},
                            "license_policy": {
                                "requires_notice_file": True,
                                "license_text": "Test License Text",
                                "notice_text": "Test Notice Text",
                            },
                        }
                    ],
                }
                manifest_path = tmp_path / "bundles.json"
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                reg_path = tmp_path / "suite_paths.json"
                media_root = tmp_path / "media"

                store = bundle_store.BundleStore(
                    manifest_path=manifest_path,
                    default_media_root=media_root,
                    registry_path=reg_path,
                )

                # Pre-seed partial .part file to verify HTTP Range resume.
                part_file = store.artifact_dest_path("art_good").with_name("good.bin.part")
                part_file.parent.mkdir(parents=True, exist_ok=True)
                part_file.write_bytes(payload[:5000])

                status = store.download_bundle(
                    "test-bundle",
                    disk_usage_fn=lambda _p: SimpleNamespace(free=100 * bundle_store.GIB),
                )
                self.assertTrue(status["installed"])
                self.assertTrue(range_headers_seen and range_headers_seen[0] == "bytes=5000-")
                self.assertFalse(part_file.exists())
                self.assertEqual(len(status["notice_files"]), 2)
                self.assertTrue((media_root / "bundles" / "test-bundle" / "LICENSE.txt").is_file())
                self.assertTrue((media_root / "bundles" / "test-bundle" / "NOTICE.txt").is_file())

                # Verify SHA-256 mismatch rejects and deletes .part file.
                with self.assertRaises(ValueError):
                    store.download_artifact(
                        "art_bad",
                        disk_usage_fn=lambda _p: SimpleNamespace(free=100 * bundle_store.GIB),
                    )
                self.assertFalse(
                    store.artifact_dest_path("art_bad").with_name("bad.bin.part").exists()
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


class TestCheckFitAndLadder(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = json.loads(
            (ROOT / "catalog" / "bundles.json").read_text(encoding="utf-8")
        )
        self.artifacts = self.manifest["artifacts"]
        self.bundles = {b["id"]: b for b in self.manifest["bundles"]}

    def test_tiers_8gb_12gb_16gb_24gb_and_igpu(self) -> None:
        hw_8 = _make_hw_info(name="RTX 4060", vendor="nvidia", total_gib=8.0, free_gib=7.2, avail_ram_gib=24.0, sm_major=8, sm_minor=9)
        hw_12 = _make_hw_info(name="RTX 4070", vendor="nvidia", total_gib=12.0, free_gib=11.2, avail_ram_gib=32.0, sm_major=8, sm_minor=9)
        hw_16 = _make_hw_info(name="RTX 5060 Ti", vendor="nvidia", total_gib=15.93, free_gib=13.5, avail_ram_gib=32.0, sm_major=12, sm_minor=0)
        hw_24 = _make_hw_info(name="RTX 4090", vendor="nvidia", total_gib=24.0, free_gib=23.2, avail_ram_gib=64.0, sm_major=8, sm_minor=9)
        hw_igpu = _make_hw_info(name="Intel Iris Xe", vendor="intel", total_gib=0.5, free_gib=0.5, avail_ram_gib=10.0, is_igpu=True, shared_gib=7.6)

        # Z-Image-Turbo INT8 fits comfortably on 16GB & 24GB
        rep_16 = check_fit.estimate_check_fit(self.bundles["z-image-turbo-int8"], self.artifacts, hw_16)
        self.assertEqual(rep_16["recommended_rung"], 0)
        self.assertEqual(rep_16["fit_status"], "optimal")

        rep_24 = check_fit.estimate_check_fit(self.bundles["z-image-turbo-int8"], self.artifacts, hw_24)
        self.assertEqual(rep_24["recommended_rung"], 0)

        # Wan 2.2 TI2V-5B forces VAE tiling on ALL rungs (even Rung 0)
        wan_8 = check_fit.estimate_check_fit(self.bundles["wan22-ti2v-5b-fp16"], self.artifacts, hw_8)
        self.assertEqual(len(wan_8["attempts"]), 7)
        self.assertIn("--vae-tiling", wan_8["attempts"][0]["cli_flags"])
        self.assertIn("--temporal-tiling", wan_8["attempts"][0]["cli_flags"])
        self.assertLess(wan_8["attempts"][2]["max_vram_cap_gib"], hw_8["primary_gpu"]["free_vram_gib"])
        self.assertGreaterEqual(wan_8["recommended_rung"], 2)

        # 12 GB can run Z-Image-Turbo INT8 with Rung 0
        z_12 = check_fit.estimate_check_fit(self.bundles["z-image-turbo-int8"], self.artifacts, hw_12)
        self.assertEqual(z_12["recommended_rung"], 0)

        # iGPU-only laptop uses shared pool (~5.05 GiB) and warns on video
        igpu_vid = check_fit.estimate_check_fit(self.bundles["wan22-ti2v-5b-fp16"], self.artifacts, hw_igpu)
        self.assertEqual(igpu_vid["usable_vram_gib"], 5.05)
        self.assertTrue(igpu_vid["hardware_warnings"])

        # Low RAM triggers Rung 4 --params-backend disk
        hw_low_ram = _make_hw_info(name="RTX 4060", vendor="nvidia", total_gib=8.0, free_gib=7.2, avail_ram_gib=4.0, sm_major=8, sm_minor=9)
        low_ram_rep = check_fit.estimate_check_fit(self.bundles["wan22-ti2v-5b-fp16"], self.artifacts, hw_low_ram)
        self.assertTrue(low_ram_rep["ram_guard"]["disk_streaming_required"])
        self.assertIn("--params-backend", low_ram_rep["attempts"][4]["cli_flags"])
        self.assertIn("disk", low_ram_rep["attempts"][4]["cli_flags"])

        # Local downgrade detected in Rung 5
        downgrade_rep = check_fit.estimate_check_fit(
            self.bundles["wan22-ti2v-5b-fp16"],
            self.artifacts,
            hw_8,
            available_local_bundles={"wan22-ti2v-5b-q4km"},
        )
        self.assertTrue(downgrade_rep["attempts"][5]["local_downgrade_available"])

        # Rung 6 steps down video frames/resolution with a concise UI toast
        r6 = wan_8["attempts"][6]
        self.assertLess(r6["adjusted_video_frames"], 121)
        self.assertTrue(r6["ui_toast"])

        # Dropdown catalog helper returns all 8 bundles
        catalog = check_fit.filter_catalog_for_hardware(self.manifest, hw_16)
        self.assertEqual(len(catalog), 8)


if __name__ == "__main__":
    unittest.main()
