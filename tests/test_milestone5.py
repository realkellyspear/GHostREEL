# SPDX-License-Identifier: MIT
"""Milestone 5 tests: progress parsing, frozen paths, icon, and LGPL packaging."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ghost_reel
from reel import backend_adapter, engine_manager, paths as reel_paths, remuxer


class TestProgressParsing(unittest.TestCase):
    def test_sd_server_completed_total_and_nulls(self) -> None:
        # Conditioning stage with null totals
        cond = backend_adapter.parse_sd_progress(
            {
                "status": "generating",
                "progress": {
                    "stage": "conditioning",
                    "detail": "positive_prompt",
                    "pass": 0,
                    "completed": None,
                    "total": None,
                    "unit": None,
                },
            },
            job_id="job_1",
            rung=0,
            rung_name="Full GPU Sequential Fast Path",
        )
        self.assertEqual(cond.status, "generating")
        self.assertEqual(cond.stage, "conditioning")
        self.assertEqual(cond.step, 0)
        self.assertEqual(cond.total_steps, 0)
        self.assertEqual(cond.progress_pct, 0.0)

        # Sampling stage with numeric completed/total
        samp = backend_adapter.parse_sd_progress(
            {
                "status": "generating",
                "progress": {
                    "stage": "sampling",
                    "detail": "denoise",
                    "pass": 1,
                    "completed": 4,
                    "total": 8,
                    "unit": "steps",
                },
            },
            job_id="job_1",
            rung=0,
            rung_name="Full GPU Sequential Fast Path",
        )
        self.assertEqual(samp.step, 4)
        self.assertEqual(samp.total_steps, 8)
        self.assertEqual(samp.progress_pct, 50.0)
        self.assertIn("4/8 steps", samp.message)

        # Fallback to preview.step / preview.total_steps
        prev = backend_adapter.parse_sd_progress(
            {
                "status": "generating",
                "progress": {"stage": "sampling", "completed": None, "total": None},
                "preview": {"step": 6, "total_steps": 8},
            },
            job_id="job_1",
            rung=0,
            rung_name="Full GPU Sequential Fast Path",
        )
        self.assertEqual(prev.step, 6)
        self.assertEqual(prev.total_steps, 8)
        self.assertEqual(prev.progress_pct, 75.0)

        # Completed terminal status without totals reports 100%
        done = backend_adapter.parse_sd_progress(
            {"status": "completed", "progress": {"stage": "encoding"}},
            job_id="job_1",
            rung=0,
            rung_name="Full GPU Sequential Fast Path",
        )
        self.assertEqual(done.progress_pct, 100.0)

    def test_html_treats_generating_as_active_status(self) -> None:
        html = (ROOT / "ghost_reel.html").read_text(encoding="utf-8")
        self.assertIn('"generating"', html)
        self.assertIn("/assets/ghost_reel.ico", html)


class TestFrozenPaths(unittest.TestCase):
    def test_frozen_meipass_and_localappdata_routing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_meipass = tmp_path / "meipass"
            fake_install = tmp_path / "program_files"
            fake_local = tmp_path / "localappdata"
            fake_override = tmp_path / "portable_data"

            fake_meipass.mkdir()
            (fake_install / "engines" / "vulkan").mkdir(parents=True)
            bundled_sd = fake_install / "engines" / "vulkan" / "sd-server.exe"
            bundled_sd.write_bytes(b"exe")
            (fake_meipass / "ghost_reel.html").write_text("ok", encoding="utf-8")

            with mock.patch.object(sys, "frozen", True, create=True), \
                 mock.patch.object(sys, "_MEIPASS", str(fake_meipass), create=True), \
                 mock.patch.object(sys, "executable", str(fake_install / "GHoStReel.exe")), \
                 mock.patch.dict(os.environ, {"LOCALAPPDATA": str(fake_local), "GHOST_REEL_DATA_DIR": ""}, clear=False):
                self.assertTrue(reel_paths.is_frozen())
                self.assertEqual(reel_paths.get_resource_dir(), fake_meipass.resolve())
                self.assertEqual(reel_paths.get_install_dir(), fake_install.resolve())
                self.assertEqual(reel_paths.get_data_dir(), fake_local / "GHoStReel")
                self.assertEqual(
                    reel_paths.resolve_resource("ghost_reel.html"),
                    (fake_meipass / "ghost_reel.html").resolve(),
                )

                mgr = engine_manager.EngineManager(
                    root_dir=fake_local / "GHoStReel",
                    manifest_path=ROOT / "catalog" / "engine_manifest.json",
                    install_dir=fake_install,
                )
                self.assertEqual(mgr._get_active_exe("vulkan"), bundled_sd)

            # GHOST_REEL_DATA_DIR overrides %LOCALAPPDATA%\GHoStReel
            with mock.patch.object(sys, "frozen", True, create=True), \
                 mock.patch.dict(os.environ, {"GHOST_REEL_DATA_DIR": str(fake_override)}, clear=False):
                self.assertEqual(reel_paths.get_data_dir(), fake_override)


class TestPackagingArtifacts(unittest.TestCase):
    def test_multi_size_icon(self) -> None:
        ico_path = ROOT / "assets" / "ghost_reel.ico"
        if not ico_path.is_file():
            self.skipTest("ghost_reel.ico not generated yet")
        with Image.open(ico_path) as img:
            sizes = set(img.info.get("sizes", ()))
        for expected in ((16, 16), (32, 32), (48, 48), (256, 256)):
            self.assertIn(expected, sizes)

    def test_dist_bundle_has_licenses_and_lgpl_ffmpeg(self) -> None:
        dist_dir = ROOT / "dist" / "GHoStReel"
        if not (dist_dir / "GHoStReel.exe").is_file():
            self.skipTest("dist/GHoStReel not built yet")
        self.assertTrue((dist_dir / "LICENSE").is_file())
        self.assertTrue((dist_dir / "THIRD_PARTY_LICENSES.txt").is_file())
        self.assertTrue((dist_dir / "_internal" / "assets" / "app_title_banner.png").is_file())
        self.assertTrue((dist_dir / "engines" / "vulkan" / "sd-server.exe").is_file())
        ffmpeg_exe = dist_dir / "engines" / "ffmpeg" / "ffmpeg.exe"
        self.assertTrue(ffmpeg_exe.is_file())
        ver = subprocess.run(
            [str(ffmpeg_exe), "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=remuxer.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        self.assertEqual(ver.returncode, 0)
        self.assertNotIn("--enable-gpl", ver.stdout)


class TestLiveUiPolish(unittest.TestCase):
    def test_resolve_seed_and_payload(self) -> None:
        samples = [backend_adapter.resolve_seed(-1) for _ in range(5)]
        for s in samples:
            self.assertIsInstance(s, int)
            self.assertGreaterEqual(s, 1)
            self.assertLessEqual(s, (1 << 31) - 1)
        self.assertGreater(len(set(samples)), 1)
        self.assertEqual(backend_adapter.resolve_seed(42), 42)
        self.assertEqual(backend_adapter.resolve_seed(0), 0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            em = engine_manager.EngineManager(
                root_dir=tmp_path / "app",
                manifest_path=ROOT / "catalog" / "engine_manifest.json",
            )
            from reel import bundle_store

            bs = bundle_store.BundleStore(
                manifest_path=ROOT / "catalog" / "bundles.json",
                default_media_root=tmp_path / "models",
                registry_path=tmp_path / "suite_paths.json",
            )
            adapter = backend_adapter.SdServerAdapter(
                engine_manager=em,
                bundle_store=bs,
                output_dir=tmp_path / "out",
            )
            try:
                bundle = bs.get_bundle("z-image-turbo-q4km")
                req = backend_adapter.GenerationRequest(
                    bundle_id="z-image-turbo-q4km",
                    prompt="a cute ghost",
                    seed=-1,
                )
                _, payload = adapter._build_job_payload(
                    bundle,
                    req,
                    width=512,
                    height=512,
                    video_frames=1,
                    model_selection={"recipe": "z-image-turbo", "models": {}},
                )
                self.assertGreater(payload["seed"], 0)
                self.assertLessEqual(payload["seed"], (1 << 31) - 1)
            finally:
                adapter.shutdown()

    def test_job_by_id_and_no_premature_completed_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "outputs"
            out_dir.mkdir()
            fake_img = out_dir / "done.png"
            fake_img.write_bytes(b"png")

            rt = ghost_reel.ReelRuntime(
                app_dir=tmp_path / "app",
                resource_dir=ROOT,
                registry_path=tmp_path / "suite_paths.json",
                output_dir=out_dir,
                port=5598,
                manifest_path=ROOT / "catalog" / "bundles.json",
            )
            try:
                app = ghost_reel.create_app(rt)
                client = TestClient(app)

                self.assertEqual(client.get("/api/jobs/nonexistent").status_code, 404)

                entered_finalizing = threading.Event()
                release_result = threading.Event()

                def _fake_generate(req, *, progress_cb=None, cancel_event=None):
                    if progress_cb is not None:
                        progress_cb(
                            backend_adapter.GenerationProgress(
                                job_id="sd_1",
                                status="completed",
                                rung=0,
                                rung_name="Full GPU",
                                stage="encoding",
                                step=8,
                                total_steps=8,
                                progress_pct=100.0,
                            )
                        )
                    entered_finalizing.set()
                    release_result.wait(timeout=5.0)
                    return backend_adapter.GenerationResult(
                        job_id="sd_1",
                        bundle_id=req.bundle_id,
                        modality="image",
                        output_path=fake_img,
                        rung_used=0,
                        rung_name="Full GPU",
                        width=512,
                        height=512,
                        video_frames=1,
                        elapsed_sec=1.23,
                        seed=123456,
                    )

                with mock.patch.object(
                    rt.bundle_store,
                    "bundle_status",
                    return_value={"installed": True, "missing_bytes": 0, "total_bytes": 0, "missing_artifacts": []},
                ), mock.patch.object(rt.adapter, "generate", side_effect=_fake_generate):
                    started = client.post(
                        "/api/generate",
                        json={"bundle_id": "z-image-turbo-q4km", "prompt": "test ghost", "seed": -1},
                    )
                    self.assertEqual(started.status_code, 202)
                    job_id = started.json()["job_id"]

                    self.assertTrue(entered_finalizing.wait(timeout=3.0))
                    mid = client.get(f"/api/jobs/{job_id}")
                    self.assertEqual(mid.status_code, 200)
                    self.assertEqual(mid.json()["status"], "finalizing")
                    self.assertIsNone(mid.json()["result"])

                    release_result.set()
                    done = None
                    for _ in range(40):
                        resp = client.get(f"/api/jobs/{job_id}")
                        self.assertEqual(resp.status_code, 200)
                        if resp.json()["status"] == "completed":
                            done = resp.json()
                            break
                        time.sleep(0.05)

                    self.assertIsNotNone(done)
                    self.assertEqual(done["result"]["seed"], 123456)
                    self.assertEqual(done["result"]["url"], "/outputs/done.png")
            finally:
                rt.shutdown()

    def test_ui_polish_wiring(self) -> None:
        html = (ROOT / "ghost_reel.html").read_text(encoding="utf-8")
        self.assertIn("THEME_ICON_SUN", html)
        self.assertIn("THEME_ICON_MOON", html)
        self.assertIn('iconEl.dataset.icon = "moon"', html)
        self.assertIn('iconEl.dataset.icon = "sun"', html)
        self.assertIn("state.bundles.find((b) => b.installed)", html)
        self.assertIn("pollJobFallback", html)
        self.assertIn('"/api/jobs/" + encodeURIComponent(jobId)', html)
        self.assertIn("resetJobState()", html)
        self.assertIn("Seed ${result.seed}", html)


class TestUxBrandingAndOutputFolder(unittest.TestCase):
    def test_wan22_default_steps_lowered_to_25(self) -> None:
        import json

        manifest = json.loads((ROOT / "catalog" / "bundles.json").read_text(encoding="utf-8"))
        by_id = {b["id"]: b for b in manifest["bundles"]}
        self.assertEqual(by_id["wan22-ti2v-5b-fp16"]["execution"]["defaults"]["steps"], 25)
        self.assertEqual(by_id["wan22-ti2v-5b-q4km"]["execution"]["defaults"]["steps"], 25)

    def test_output_dir_persistence_open_and_picker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app_dir = tmp_path / "app"
            custom_out = tmp_path / "my_renders"
            picked_out = tmp_path / "picked_renders"
            rt = ghost_reel.ReelRuntime(
                app_dir=app_dir,
                resource_dir=ROOT,
                registry_path=tmp_path / "suite_paths.json",
                port=5597,
                manifest_path=ROOT / "catalog" / "bundles.json",
            )
            try:
                app = ghost_reel.create_app(rt)
                client = TestClient(app)

                resp = client.post("/api/settings", json={"output_dir": str(custom_out)})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(Path(resp.json()["output_dir"]).resolve(), custom_out.resolve())
                self.assertEqual(rt.output_dir.resolve(), custom_out.resolve())
                self.assertEqual(rt.adapter.output_dir.resolve(), custom_out.resolve())

                # Fresh runtime without explicit output_dir loads persisted value
                rt2 = ghost_reel.ReelRuntime(
                    app_dir=app_dir,
                    resource_dir=ROOT,
                    registry_path=tmp_path / "suite_paths.json",
                    port=5596,
                    manifest_path=ROOT / "catalog" / "bundles.json",
                )
                try:
                    self.assertEqual(rt2.output_dir.resolve(), custom_out.resolve())
                finally:
                    rt2.shutdown()

                # Gallery reads from active output folder
                sample = custom_out / "render_001.png"
                sample.write_bytes(b"pngdata")
                gal = client.get("/api/gallery")
                self.assertEqual(gal.status_code, 200)
                self.assertEqual([i["filename"] for i in gal.json()["items"]], ["render_001.png"])

                # Open folder calls os.startfile on Windows
                with mock.patch("os.startfile", create=True) as startfile_mock:
                    open_resp = client.post("/api/output-dir/open")
                    self.assertEqual(open_resp.status_code, 200)
                    if sys.platform == "win32":
                        startfile_mock.assert_called_once_with(str(custom_out.resolve()))

                # Folder picker updates output_dir when chosen and leaves unchanged on cancel
                class _FakeWindow:
                    def __init__(self, result):
                        self._result = result

                    def create_file_dialog(self, dialog_type, directory=""):
                        return self._result

                picked = ghost_reel.pick_output_folder_from_window(rt, _FakeWindow((str(picked_out),)))
                self.assertTrue(picked["selected"])
                self.assertEqual(rt.output_dir.resolve(), picked_out.resolve())

                cancelled = ghost_reel.pick_output_folder_from_window(rt, _FakeWindow(None))
                self.assertFalse(cancelled["selected"])
                self.assertEqual(rt.output_dir.resolve(), picked_out.resolve())
            finally:
                rt.shutdown()

    def test_webview2_context_menu_patch_enables_default_menu(self) -> None:
        class _FakeSettings:
            AreDefaultContextMenusEnabled = False
            AreDevToolsEnabled = True

        class _FakeCoreWebView2:
            Settings = _FakeSettings()

        class _FakeSender:
            CoreWebView2 = _FakeCoreWebView2()

        class _FakeArgs:
            IsSuccess = True

        class _FakeEdgeChrome:
            def on_webview_ready(self, sender, args):
                return "ok"

        fake_mod = mock.MagicMock()
        fake_mod.EdgeChrome = _FakeEdgeChrome
        with mock.patch.dict(sys.modules, {"webview.platforms.edgechromium": fake_mod}):
            ghost_reel._enable_webview2_context_menu()
            sender = _FakeSender()
            res = _FakeEdgeChrome().on_webview_ready(sender, _FakeArgs())
            self.assertEqual(res, "ok")
            self.assertTrue(sender.CoreWebView2.Settings.AreDefaultContextMenusEnabled)
            self.assertFalse(sender.CoreWebView2.Settings.AreDevToolsEnabled)

    def test_html_branding_banner_output_folder_and_duration(self) -> None:
        html = (ROOT / "ghost_reel.html").read_text(encoding="utf-8")
        self.assertIn("<title>GHostREEL</title>", html)
        self.assertIn("/assets/app_title_banner.png", html)
        self.assertIn('id="railBanner"', html)
        self.assertIn('id="pickOutputDirBtn"', html)
        self.assertIn('id="openOutputDirBtn"', html)
        self.assertIn('id="framesDuration"', html)
        self.assertIn("updateFramesDurationLabel", html)
        self.assertIn("user-select: text;", html)


class TestInfoModalAndExternalLinks(unittest.TestCase):
    def test_api_info_and_external_link_allowlist(self) -> None:
        from reel import __version__

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            rt = ghost_reel.ReelRuntime(
                app_dir=tmp_path / "app",
                resource_dir=ROOT,
                registry_path=tmp_path / "suite_paths.json",
                port=5595,
                manifest_path=ROOT / "catalog" / "bundles.json",
            )
            try:
                app = ghost_reel.create_app(rt)
                client = TestClient(app)

                info_resp = client.get("/api/info")
                self.assertEqual(info_resp.status_code, 200)
                info = info_resp.json()
                self.assertEqual(info["name"], "GHostREEL")
                self.assertEqual(info["tagline"], "GPU HOST to RENDER EVERYTHING EXPLICITLY LOCALLY")
                self.assertEqual(info["version"], __version__)
                self.assertEqual(info["engine"], "sd-server")
                self.assertIn("active_backend", info)
                self.assertIn("LGPL FFmpeg", info["license_summary"])
                self.assertEqual(info["links"]["github"], "https://github.com/realkellyspear/GHostREEL")
                self.assertEqual(info["links"]["website"], "https://www.wildemindpress.com")
                self.assertEqual(info["links"]["email"], "info@wildemindpress.com")
                self.assertEqual(info["links"]["mailto"], "mailto:info@wildemindpress.com")

                allowed = [
                    "https://github.com/realkellyspear/GHostREEL",
                    "https://www.wildemindpress.com",
                    "mailto:info@wildemindpress.com",
                ]
                with mock.patch("webbrowser.open") as wb_open:
                    for url in allowed:
                        r = client.post("/api/open-external", json={"url": url})
                        self.assertEqual(r.status_code, 200, f"Expected allowlisted {url} to succeed")
                        self.assertEqual(r.json()["url"], url)
                    self.assertEqual(wb_open.call_count, 3)

                    blocked = [
                        "http://example.com",
                        "https://evil.example/phish",
                        "javascript:alert(1)",
                        "file:///C:/Windows/win.ini",
                        "cmd://calc",
                    ]
                    for bad in blocked:
                        r = client.post("/api/open-external", json={"url": bad})
                        self.assertEqual(r.status_code, 400, f"Expected blocked {bad} to return 400")
                    self.assertEqual(wb_open.call_count, 3)

                desktop_api = ghost_reel.ReelDesktopApi(rt)
                with mock.patch("webbrowser.open") as wb_open:
                    res = desktop_api.open_external("https://www.wildemindpress.com")
                    self.assertTrue(res["opened"])
                    wb_open.assert_called_once_with("https://www.wildemindpress.com")
                    with self.assertRaises(ValueError):
                        desktop_api.open_external("https://example.com")
            finally:
                rt.shutdown()

    def test_html_info_modal_markup_and_wiring(self) -> None:
        html = (ROOT / "ghost_reel.html").read_text(encoding="utf-8")
        for token in (
            'id="infoBtn"',
            'id="infoModal"',
            'id="helpBtn"',
            'id="helpModal"',
            'id="helpModalClose"',
            "GPU HOST to RENDER EVERYTHING EXPLICITLY LOCALLY",
            "The Basics",
            "Advanced Options",
            "Negative Prompt",
            "https://github.com/realkellyspear/GHostREEL",
            "https://www.wildemindpress.com",
            "mailto:info@wildemindpress.com",
            'id="copyEmailBtn"',
            "openExternalLink",
            "LGPL FFmpeg",
        ):
            self.assertIn(token, html)
        info_start = html.index('id="infoModal"')
        help_start = html.index('id="helpModal"')
        info_block = html[info_start:help_start]
        self.assertNotIn(">GHostREEL</div>", info_block)


if __name__ == "__main__":
    unittest.main()
