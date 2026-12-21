# SPDX-License-Identifier: MIT
"""Milestone 4 tests: pre-flight flag reconciliations, FastAPI routes, and monochrome UI."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ghost_reel
from reel import check_fit, remuxer


class TestPreflightReconciliations(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = json.loads(
            (ROOT / "catalog" / "bundles.json").read_text(encoding="utf-8")
        )
        self.artifacts = self.manifest["artifacts"]
        self.bundles = {b["id"]: b for b in self.manifest["bundles"]}

    def test_recipes_match_live_sd_server(self) -> None:
        self.assertEqual(self.bundles["z-image-turbo-int8"]["execution"]["sdcpp_recipe"], "z-image-turbo")
        self.assertEqual(self.bundles["z-image-turbo-q4km"]["execution"]["sdcpp_recipe"], "z-image-turbo")
        self.assertEqual(self.bundles["wan22-ti2v-5b-fp16"]["execution"]["sdcpp_recipe"], "wan22-ti2v-5b")
        self.assertEqual(self.bundles["wan22-a14b-q4km"]["execution"]["sdcpp_recipe"], "wan22-t2v")
        self.assertEqual(self.bundles["qwen-image-21-turbo-int8"]["execution"]["sdcpp_recipe"], "qwen-image-21-turbo")
        self.assertEqual(self.bundles["qwen-image-21-turbo-q4km"]["execution"]["sdcpp_recipe"], "qwen-image-21-turbo")
        self.assertEqual(self.bundles["qwen-image-2512-q4km"]["execution"]["sdcpp_recipe"], "qwen-image")

    def test_check_fit_uses_real_sd_server_flags(self) -> None:
        hw = {
            "platform": "win32",
            "ram": {"total_gib": 31.06, "avail_gib": 14.0},
            "primary_gpu": {
                "name": "RTX 5060 Ti",
                "vendor": "nvidia",
                "dedicated_vram_gib": 15.93,
                "free_vram_gib": 13.5,
                "usable_vram_gib": 12.5,
                "is_igpu": False,
                "is_high_mem_apu": False,
                "compute_major": 12,
                "compute_minor": 0,
                "driver_version_float": 617.42,
            },
        }
        rep = check_fit.estimate_check_fit(
            self.bundles["qwen-image-21-turbo-int8"], self.artifacts, hw
        )
        r1_flags = rep["attempts"][1]["cli_flags"]
        r3_flags = rep["attempts"][3]["cli_flags"]
        r6_flags = rep["attempts"][6]["cli_flags"]

        self.assertNotIn("--prefix-kv-quant", r1_flags)
        self.assertIn("--model-args", r1_flags)
        self.assertIn("qwen_image_2_1_prefix_cache_type=q8_0", r1_flags)
        self.assertIn("qwen_image_2_1_prefix_cache_type=q4_0", r6_flags)
        self.assertNotIn("--tae-auto", r3_flags)
        self.assertEqual(r3_flags.count("--backend"), 1)
        idx = r3_flags.index("--backend")
        self.assertEqual(r3_flags[idx + 1], "te=cpu,vae=cpu")

    def test_silent_video_remux_with_real_ffmpeg(self) -> None:
        cmd_silent = remuxer.build_remux_command(
            "ffmpeg.exe", "silent.avi", "silent.mp4", video_encoder="h264_mf", has_audio=False
        )
        self.assertIn("-an", cmd_silent)
        self.assertNotIn("aac", cmd_silent)

        vr = remuxer.VideoRemuxer()
        ffmpeg_exe = vr.find_ffmpeg()
        if ffmpeg_exe is None:
            self.skipTest("ffmpeg not installed on PATH")

        with tempfile.TemporaryDirectory() as tmp:
            avi = Path(tmp) / "silent.avi"
            mp4 = Path(tmp) / "silent.mp4"
            subprocess.run(
                [
                    str(ffmpeg_exe),
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=256x256:d=0.4:r=16",
                    "-c:v",
                    "mjpeg",
                    str(avi),
                ],
                check=True,
                creationflags=remuxer.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            self.assertFalse(vr.has_audio_stream(avi))
            res = vr.remux_to_mp4(avi, output_path=mp4)
            self.assertTrue(res.remuxed)
            self.assertEqual(res.encoder_used, "h264_mf")
            self.assertTrue(mp4.is_file() and mp4.stat().st_size > 0)
            self.assertTrue(vr.probe_mp4_compatible(mp4))


class TestFastApiControlPlane(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp.name)
        self.rt = ghost_reel.ReelRuntime(
            app_dir=tmp_path / "app",
            resource_dir=ROOT,
            registry_path=tmp_path / "suite_paths.json",
            output_dir=tmp_path / "outputs",
            port=5599,
            manifest_path=ROOT / "catalog" / "bundles.json",
        )
        self.app = ghost_reel.create_app(self.rt)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.rt.shutdown()
        self._tmp.cleanup()

    def test_root_assets_and_path_traversal(self) -> None:
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("GHostREEL", r.text)

        self.assertEqual(self.client.get("/assets/ghost_reel_white.png").status_code, 200)
        self.assertEqual(self.client.get("/assets/ghost_reel_black.png").status_code, 200)
        self.assertEqual(self.client.get("/assets/app_title_banner.png").status_code, 200)
        self.assertIn(self.client.get("/assets/..%2Fghost_reel.py").status_code, (400, 404))
        self.assertIn(self.client.get("/outputs/..%2Fghost_reel.py").status_code, (400, 404))

    def test_suite_handoff_and_core_apis(self) -> None:
        st = self.client.get("/v1/status")
        self.assertEqual(st.status_code, 200)
        self.assertEqual(st.json()["engine"], "GHoSt-Reel")

        self.assertEqual(self.client.post("/v1/unload").status_code, 200)
        self.assertEqual(self.client.post("/internal/release-vram").status_code, 200)

        hw = self.client.get("/api/hardware")
        self.assertEqual(hw.status_code, 200)
        self.assertIn("primary_gpu", hw.json())

        cat = self.client.get("/api/catalog")
        self.assertEqual(cat.status_code, 200)
        self.assertEqual(len(cat.json()["bundles"]), 8)

        fit = self.client.get("/api/check-fit/z-image-turbo-q4km")
        self.assertEqual(fit.status_code, 200)
        self.assertEqual(fit.json()["bundle_id"], "z-image-turbo-q4km")

        s1 = self.client.get("/api/settings")
        self.assertEqual(s1.status_code, 200)
        s2 = self.client.post("/api/settings", json={"theme": "light", "idle_timeout_sec": 120})
        self.assertEqual(s2.status_code, 200)
        self.assertEqual(s2.json()["theme"], "light")
        self.assertEqual(s2.json()["idle_timeout_sec"], 120.0)

        gal = self.client.get("/api/gallery")
        self.assertEqual(gal.status_code, 200)
        self.assertEqual(gal.json()["items"], [])


class TestStrictMonochromeUi(unittest.TestCase):
    def test_two_themes_assets_and_zero_colored_chrome(self) -> None:
        html = (ROOT / "ghost_reel.html").read_text(encoding="utf-8")

        # Exactly two themes; no ported GHostPCP themes.
        self.assertIn('data-theme="dark"', html)
        self.assertIn('data-theme="light"', html)
        for forbidden in ("wilde-neon", "phosphor-terminal", "velvet-crimson", "paper-daylight"):
            self.assertNotIn(forbidden, html)

        # Required branding assets & inline SVG icons.
        self.assertIn("#09090D", html)
        self.assertIn("#FFFFFF", html)
        self.assertIn("/assets/ghost_reel_white.png", html)
        self.assertIn("/assets/ghost_reel_black.png", html)
        self.assertIn('stroke="currentColor"', html)

        # Assert zero saturated/colored hex codes exist anywhere in <style>.
        style_match = re.search(r"<style>(.*?)</style>", html, re.DOTALL)
        self.assertIsNotNone(style_match)
        style_css = style_match.group(1)
        hex_colors = re.findall(r"#([0-9a-fA-F]{6})\b", style_css)
        self.assertTrue(hex_colors)
        for hx in hex_colors:
            r, g, b = int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)
            chroma = max(r, g, b) - min(r, g, b)
            self.assertLessEqual(
                chroma,
                16,
                f"Found non-monochrome UI color #{hx} (chroma={chroma}) in ghost_reel.html <style>",
            )


if __name__ == "__main__":
    unittest.main()
