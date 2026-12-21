# SPDX-License-Identifier: MIT
"""Milestone 3 tests: CHECK FIT patches, remuxer, VRAM handoff, and adapter."""
from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reel import backend_adapter, bundle_store, check_fit, engine_manager, hardware, remuxer, vram_handoff


def _make_hw(
    *,
    total_vram_gib: float,
    free_vram_gib: float,
    total_ram_gib: float,
    avail_ram_gib: float,
    sm_major: int = 12,
    sm_minor: int = 0,
) -> dict:
    gpu = {
        "name": "NVIDIA Test GPU",
        "vendor": "nvidia",
        "dedicated_vram_gib": total_vram_gib,
        "free_vram_gib": free_vram_gib,
        "shared_system_gib": 16.0,
        "is_igpu": False,
        "is_high_mem_apu": False,
        "compute_major": sm_major,
        "compute_minor": sm_minor,
        "driver_version_float": 617.42,
    }
    gpu["usable_vram_gib"] = hardware.compute_usable_vram_gib(gpu, avail_ram_gib)
    return {
        "platform": "win32",
        "ram": {"total_gib": total_ram_gib, "avail_gib": avail_ram_gib},
        "primary_gpu": gpu,
        "gpus": [gpu],
    }


class TestMilestone2Patches(unittest.TestCase):
    def setUp(self) -> None:
        self.manifest = json.loads(
            (ROOT / "catalog" / "bundles.json").read_text(encoding="utf-8")
        )
        self.artifacts = self.manifest["artifacts"]
        self.bundles = {b["id"]: b for b in self.manifest["bundles"]}

    def test_rung4_preserves_gpu_tiled_vae_when_it_fits(self) -> None:
        # RTX 5060 Ti 16 GB with low available RAM triggers Rung 4 disk streaming.
        hw_16_low_ram = _make_hw(
            total_vram_gib=15.93,
            free_vram_gib=13.5,
            total_ram_gib=31.06,
            avail_ram_gib=13.6,
        )
        rep = check_fit.estimate_check_fit(
            self.bundles["wan22-ti2v-5b-fp16"], self.artifacts, hw_16_low_ram
        )
        self.assertEqual(rep["recommended_rung"], 4)
        r4 = rep["attempts"][4]
        self.assertTrue(r4["preserves_gpu_vae"])
        self.assertIn("--params-backend", r4["cli_flags"])
        self.assertIn("disk", r4["cli_flags"])
        self.assertNotIn("vae=cpu", r4["cli_flags"])

        # Tiny 2.5 GiB GPU cannot fit 3.13 GiB tiled VAE -> Rung 4 falls back to Rung 3 CPU VAE.
        hw_tiny = _make_hw(
            total_vram_gib=3.5,
            free_vram_gib=3.0,
            total_ram_gib=31.06,
            avail_ram_gib=10.0,
        )
        rep_tiny = check_fit.estimate_check_fit(
            self.bundles["wan22-ti2v-5b-fp16"], self.artifacts, hw_tiny
        )
        r4_tiny = rep_tiny["attempts"][4]
        self.assertFalse(r4_tiny["preserves_gpu_vae"])
        self.assertIn("te=cpu,vae=cpu", r4_tiny["cli_flags"])
        self.assertEqual(r4_tiny["cli_flags"].count("--backend"), 1)

    def test_ram_warning_logic_total_vs_avail(self) -> None:
        # 31.06 GiB installed (>= 32 * 0.90 = 28.8 GiB) with plenty of free RAM -> NO warnings.
        hw_ok = _make_hw(
            total_vram_gib=15.93,
            free_vram_gib=13.5,
            total_ram_gib=31.06,
            avail_ram_gib=24.0,
        )
        rep_ok = check_fit.estimate_check_fit(
            self.bundles["wan22-ti2v-5b-fp16"], self.artifacts, hw_ok
        )
        self.assertEqual(rep_ok["hardware_warnings"], [])

        # 16 GiB installed (< 28.8 GiB floor) -> floor warning emitted.
        hw_small = _make_hw(
            total_vram_gib=15.93,
            free_vram_gib=13.5,
            total_ram_gib=16.0,
            avail_ram_gib=15.5,
        )
        rep_small = check_fit.estimate_check_fit(
            self.bundles["wan22-ti2v-5b-fp16"], self.artifacts, hw_small
        )
        self.assertTrue(any("Installed RAM" in w for w in rep_small["hardware_warnings"]))
        self.assertFalse(any("Available RAM" in w for w in rep_small["hardware_warnings"]))

        # Low available RAM (< ram_peak + 2.0) -> live disk streaming warning emitted.
        hw_tight_avail = _make_hw(
            total_vram_gib=15.93,
            free_vram_gib=13.5,
            total_ram_gib=31.06,
            avail_ram_gib=13.6,
        )
        rep_tight = check_fit.estimate_check_fit(
            self.bundles["wan22-ti2v-5b-fp16"], self.artifacts, hw_tight_avail
        )
        self.assertFalse(any("Installed RAM" in w for w in rep_tight["hardware_warnings"]))
        self.assertTrue(any("Available RAM" in w for w in rep_tight["hardware_warnings"]))

    def test_rung5_telemetry_and_attempt_summary(self) -> None:
        hw = _make_hw(
            total_vram_gib=15.93,
            free_vram_gib=13.5,
            total_ram_gib=31.06,
            avail_ram_gib=24.0,
        )
        rep = check_fit.estimate_check_fit(
            self.bundles["wan22-ti2v-5b-fp16"], self.artifacts, hw
        )
        r5 = rep["attempts"][5]
        self.assertFalse(r5["available"])
        self.assertTrue(r5["fits_vram"])
        self.assertTrue(r5["skip_reason"])

        self.assertIn("attempt_summary", rep)
        self.assertEqual(len(rep["attempt_summary"]), 7)
        s5 = rep["attempt_summary"][5]
        self.assertFalse(s5["available"])
        self.assertTrue(s5["fits_vram"])
        self.assertEqual(s5["skip_reason"], r5["skip_reason"])


class TestVideoRemuxer(unittest.TestCase):
    def test_lgpl_commands_and_forbidden_encoders(self) -> None:
        mf_cmd = remuxer.build_remux_command(
            "ffmpeg.exe", "in.avi", "out.mp4", video_encoder="h264_mf"
        )
        self.assertIn("h264_mf", mf_cmd)
        self.assertIn("aac", mf_cmd)
        self.assertIn("+faststart", mf_cmd)
        self.assertNotIn("libx264", mf_cmd)

        oh_cmd = remuxer.build_remux_command(
            "ffmpeg.exe", "in.webm", "out.mp4", video_encoder="libopenh264"
        )
        self.assertIn("libopenh264", oh_cmd)
        self.assertIn("aac", oh_cmd)
        self.assertIn("+faststart", oh_cmd)
        self.assertNotIn("libx264", oh_cmd)

        with self.assertRaises(ValueError):
            remuxer.build_remux_command("ffmpeg.exe", "in.avi", "out.mp4", video_encoder="libx264")
        with self.assertRaises(ValueError):
            remuxer.build_remux_command("ffmpeg.exe", "in.avi", "out.mp4", video_encoder="libx265")

    def test_h264_mf_fallback_to_libopenh264(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_ffmpeg = tmp_path / "ffmpeg.exe"
            fake_ffmpeg.write_bytes(b"exe")
            src = tmp_path / "clip.avi"
            src.write_bytes(b"raw-avi-data")
            dst = tmp_path / "clip.mp4"

            calls: list[list[str]] = []

            def _fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                if "-select_streams" in cmd:
                    return SimpleNamespace(returncode=0, stdout='{"streams":[]}', stderr="")
                if "h264_mf" in cmd:
                    return SimpleNamespace(returncode=1, stderr="h264_mf unavailable")
                out_file = Path(cmd[-1])
                out_file.write_bytes(b"valid-mp4-bytes")
                return SimpleNamespace(returncode=0, stderr="")

            vr = remuxer.VideoRemuxer(ffmpeg_path=fake_ffmpeg)
            with mock.patch.object(remuxer.subprocess, "run", side_effect=_fake_run):
                res = vr.remux_to_mp4(src, output_path=dst, remove_source=True)

            ffmpeg_calls = [c for c in calls if "-select_streams" not in c]
            self.assertEqual(len(ffmpeg_calls), 2)
            self.assertTrue(res.fallback_used)
            self.assertEqual(res.encoder_used, "libopenh264")
            self.assertTrue(res.remuxed)
            self.assertTrue(dst.is_file())
            self.assertFalse(src.exists())

    def test_ensure_webview_mp4_fast_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "native.mp4"
            mp4.write_bytes(b"mp4")
            vr = remuxer.VideoRemuxer()
            with mock.patch.object(vr, "probe_mp4_compatible", return_value=True):
                res = vr.ensure_webview_mp4(mp4)
            self.assertFalse(res.remuxed)
            self.assertEqual(res.encoder_used, "copy/native")


class TestVramHandoff(unittest.TestCase):
    def test_release_peer_vram_without_origin_header(self) -> None:
        state = {"resident_model": "gemma-4-12b.gguf"}
        seen_origins: list[str | None] = []
        unload_called = False

        class _PeerHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/v1/status":
                    seen_origins.append(self.headers.get("Origin"))
                    body = json.dumps({"engine": "GHostPCP", **state}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                nonlocal unload_called
                if self.path == "/v1/unload":
                    seen_origins.append(self.headers.get("Origin"))
                    unload_called = True
                    state["resident_model"] = None
                    body = b'{"status":"unloaded"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), _PeerHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        probe_calls = 0

        def _fake_probe() -> dict:
            nonlocal probe_calls
            probe_calls += 1
            return _make_hw(total_vram_gib=16.0, free_vram_gib=14.8, total_ram_gib=32.0, avail_ram_gib=24.0)

        try:
            res = vram_handoff.release_peer_vram(
                ports=(port,),
                settle_sec=0.0,
                probe_fn=_fake_probe,
            )
            self.assertTrue(unload_called)
            self.assertTrue(res["vram_released"])
            self.assertEqual(probe_calls, 1)
            self.assertEqual(len(res["released_peers"]), 1)
            self.assertEqual(res["released_peers"][0]["port"], port)
            self.assertTrue(all(o is None for o in seen_origins))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_idle_unload_manager(self) -> None:
        fired = threading.Event()
        mgr = vram_handoff.IdleUnloadManager(unload_callback=fired.set, idle_timeout_sec=0.1)
        mgr.mark_busy()
        time.sleep(0.15)
        self.assertFalse(fired.is_set())
        mgr.mark_idle()
        self.assertTrue(fired.wait(timeout=1.0))

        fired2 = threading.Event()
        mgr2 = vram_handoff.IdleUnloadManager(unload_callback=fired2.set, idle_timeout_sec=0.1)
        mgr2.mark_idle()
        mgr2.shutdown()
        time.sleep(0.15)
        self.assertFalse(fired2.is_set())


class TestSdServerAdapter(unittest.TestCase):
    def _start_mock_sd_server(self, *, fail_first_oom: bool = False, hang_until_cancel: bool = False):
        png_bytes = b"\x89PNG\r\n\x1a\nFAKEPNG"
        png_b64 = base64.b64encode(png_bytes).decode("ascii")
        state = {"submits": 0, "cancels": 0, "polls": 0, "jobs": {}}

        class _MockHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/sdcpp/v1/capabilities":
                    body = b'{"runtime":{"state":"empty"}}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path.startswith("/sdcpp/v1/jobs/"):
                    job_id = self.path.rsplit("/", 1)[-1]
                    job = state["jobs"].get(job_id)
                    if not job:
                        self.send_response(404)
                        self.end_headers()
                        return
                    state["polls"] += 1
                    job["polls"] += 1

                    if job.get("cancelled"):
                        payload = {"id": job_id, "status": "cancelled", "result": None, "error": {"code": "cancelled", "message": "Cancelled"}}
                    elif hang_until_cancel:
                        payload = {"id": job_id, "status": "running", "progress": {"stage": "sampling", "step": 1, "total_steps": 8}}
                    elif job["polls"] == 1:
                        payload = {"id": job_id, "status": "running", "progress": {"stage": "sampling", "step": 4, "total_steps": 8}}
                    elif job.get("oom"):
                        payload = {
                            "id": job_id,
                            "status": "failed",
                            "result": None,
                            "error": {"code": "out_of_memory", "message": "vkAllocateMemory failed"},
                        }
                    else:
                        payload = {
                            "id": job_id,
                            "status": "completed",
                            "progress": {"stage": "done", "step": 8, "total_steps": 8},
                            "result": {
                                "output_format": "png",
                                "images": [{"index": 0, "b64_json": png_b64}],
                            },
                            "error": None,
                        }
                    body = json.dumps(payload).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path in ("/sdcpp/v1/img_gen", "/sdcpp/v1/vid_gen"):
                    length = int(self.headers.get("Content-Length") or 0)
                    if length:
                        self.rfile.read(length)
                    state["submits"] += 1
                    job_id = f"job_{state['submits']}"
                    is_oom = fail_first_oom and state["submits"] == 1
                    state["jobs"][job_id] = {"polls": 0, "oom": is_oom, "cancelled": False}
                    body = json.dumps(
                        {"id": job_id, "status": "queued", "poll_url": f"/sdcpp/v1/jobs/{job_id}"}
                    ).encode()
                    self.send_response(202)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path.startswith("/sdcpp/v1/jobs/") and self.path.endswith("/cancel"):
                    parts = self.path.split("/")
                    job_id = parts[-2]
                    state["cancels"] += 1
                    if job_id in state["jobs"]:
                        state["jobs"][job_id]["cancelled"] = True
                    body = b'{"status":"cancelling"}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(404)
                self.end_headers()

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, thread, f"http://127.0.0.1:{port}", state, png_bytes

    def _make_store(self, tmp_path: Path) -> bundle_store.BundleStore:
        manifest = {
            "schema_version": "2.0.0",
            "artifacts": {
                "dit": {
                    "role": "diffusion_model",
                    "sdcpp_subdir": "diffusion_models",
                    "filename": "tiny.gguf",
                    "format": "gguf_q4_k_m",
                    "size_bytes": 1000,
                    "sha256": "a" * 64,
                    "license_id": "apache-2.0",
                    "sources": [],
                }
            },
            "bundles": [
                {
                    "id": "tiny-img",
                    "display_name": "Tiny Image",
                    "modality": "image",
                    "downgrade_bundle_id": None,
                    "hardware_requirements": {"min_system_ram_gib": 4.0},
                    "check_fit_profile": {
                        "vae_compression": [1, 16, 16],
                        "patch_size": [1, 1],
                        "hidden_dim": 1024,
                        "dit_layers": 12,
                        "prefix_kv_per_4k_f16_gib": 0.0,
                    },
                    "components": {"diffusion_model": "dit"},
                    "license_policy": {"badge": "Apache 2.0", "requires_notice_file": False},
                    "execution": {
                        "sdcpp_recipe": "tiny",
                        "defaults": {"steps": 8, "cfg_scale": 1.0, "sampling_method": "euler", "width": 1024, "height": 1024},
                        "constraints": {"dim_multiple": 16, "frame_rule": None},
                    },
                }
            ],
        }
        mpath = tmp_path / "bundles.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        media = tmp_path / "media"
        f = media / "diffusion_models" / "tiny.gguf"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 1000)
        return bundle_store.BundleStore(
            manifest_path=mpath,
            default_media_root=media,
            registry_path=tmp_path / "suite_paths.json",
        )

    def test_img_gen_success_and_progress(self) -> None:
        server, thread, url, state, expected_png = self._start_mock_sd_server()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                adapter = backend_adapter.SdServerAdapter(
                    engine_manager=engine_manager.EngineManager(root_dir=tmp_path),
                    bundle_store=self._make_store(tmp_path),
                    output_dir=tmp_path / "outputs",
                    poll_interval_sec=0.02,
                    peer_ports=(),
                    peer_settle_sec=0.0,
                    probe_fn=lambda: _make_hw(total_vram_gib=16.0, free_vram_gib=14.0, total_ram_gib=32.0, avail_ram_gib=24.0),
                )
                seen_progress: list[backend_adapter.GenerationProgress] = []
                with mock.patch.object(adapter, "_ensure_worker", return_value=url):
                    result = adapter.generate(
                        backend_adapter.GenerationRequest(bundle_id="tiny-img", prompt="cute ghost"),
                        progress_cb=seen_progress.append,
                    )
                adapter.shutdown()
                self.assertEqual(result.output_path.read_bytes(), expected_png)
                self.assertEqual(result.rung_used, 0)
                self.assertGreaterEqual(len(seen_progress), 2)
                self.assertEqual(state["submits"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_oom_retries_next_rung_and_succeeds(self) -> None:
        server, thread, url, state, expected_png = self._start_mock_sd_server(fail_first_oom=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                adapter = backend_adapter.SdServerAdapter(
                    engine_manager=engine_manager.EngineManager(root_dir=tmp_path),
                    bundle_store=self._make_store(tmp_path),
                    output_dir=tmp_path / "outputs",
                    poll_interval_sec=0.02,
                    peer_ports=(),
                    peer_settle_sec=0.0,
                    probe_fn=lambda: _make_hw(total_vram_gib=16.0, free_vram_gib=14.0, total_ram_gib=32.0, avail_ram_gib=24.0),
                )
                with mock.patch.object(adapter, "_ensure_worker", return_value=url):
                    result = adapter.generate(
                        backend_adapter.GenerationRequest(bundle_id="tiny-img", prompt="cute ghost")
                    )
                adapter.shutdown()
                self.assertEqual(state["submits"], 2)
                self.assertEqual(result.rung_used, 1)
                self.assertEqual(len(result.attempts_tried), 2)
                self.assertEqual(result.output_path.read_bytes(), expected_png)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_cancel_sends_cancel_endpoint(self) -> None:
        server, thread, url, state, _ = self._start_mock_sd_server(hang_until_cancel=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                adapter = backend_adapter.SdServerAdapter(
                    engine_manager=engine_manager.EngineManager(root_dir=tmp_path),
                    bundle_store=self._make_store(tmp_path),
                    output_dir=tmp_path / "outputs",
                    poll_interval_sec=0.02,
                    peer_ports=(),
                    peer_settle_sec=0.0,
                    probe_fn=lambda: _make_hw(total_vram_gib=16.0, free_vram_gib=14.0, total_ram_gib=32.0, avail_ram_gib=24.0),
                )
                cancel_evt = threading.Event()

                def _trigger_cancel(prog: backend_adapter.GenerationProgress) -> None:
                    if prog.status == "running":
                        cancel_evt.set()

                with mock.patch.object(adapter, "_ensure_worker", return_value=url):
                    with self.assertRaises(backend_adapter.GenerationCancelled):
                        adapter.generate(
                            backend_adapter.GenerationRequest(bundle_id="tiny-img", prompt="cancel me"),
                            progress_cb=_trigger_cancel,
                            cancel_event=cancel_evt,
                        )
                adapter.shutdown()
                self.assertGreaterEqual(state["cancels"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_rung6_stepdown_surfaces_structured_toast(self) -> None:
        server, thread, url, _state, _png = self._start_mock_sd_server()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                adapter = backend_adapter.SdServerAdapter(
                    engine_manager=engine_manager.EngineManager(root_dir=tmp_path),
                    bundle_store=self._make_store(tmp_path),
                    output_dir=tmp_path / "outputs",
                    poll_interval_sec=0.02,
                    peer_ports=(),
                    peer_settle_sec=0.0,
                    probe_fn=lambda: _make_hw(total_vram_gib=1.0, free_vram_gib=0.9, total_ram_gib=16.0, avail_ram_gib=10.0),
                )
                fake_fit = check_fit.estimate_check_fit(
                    adapter.bundle_store.get_bundle("tiny-img"),
                    adapter.bundle_store.artifacts,
                    _make_hw(total_vram_gib=1.0, free_vram_gib=0.9, total_ram_gib=16.0, avail_ram_gib=10.0),
                )
                fake_fit["recommended_rung"] = 6
                with mock.patch.object(adapter, "_ensure_worker", return_value=url), \
                     mock.patch.object(backend_adapter, "estimate_check_fit", return_value=fake_fit):
                    result = adapter.generate(
                        backend_adapter.GenerationRequest(bundle_id="tiny-img", prompt="tiny")
                    )
                adapter.shutdown()
                self.assertEqual(result.rung_used, 6)
                self.assertIsNotNone(result.toast)
                self.assertEqual(result.toast["rung"], 6)
                self.assertIn("adjustments", result.toast)
                self.assertEqual(result.width, 768)
                self.assertEqual(result.height, 768)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
