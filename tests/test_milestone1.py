# SPDX-License-Identifier: MIT
"""Milestone 1 verification tests: hardware probe, Job Object, and engine manager."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reel import engine_manager, hardware, job_object


def _is_pid_alive_windows(pid: int) -> bool:
    """Return True if a Windows process PID is still running (STILL_ACTIVE=259)."""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    k32.GetExitCodeProcess.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int

    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
    if not handle:
        return False
    try:
        code = ctypes.c_uint32(0)
        if not k32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
            return False
        return int(code.value) == STILL_ACTIVE
    finally:
        k32.CloseHandle(ctypes.c_void_p(handle))


class TestHardwareProbe(unittest.TestCase):
    def test_live_probe_rtx_5060_ti(self) -> None:
        info = hardware.probe_hardware()
        self.assertLess(info["probe_ms"], 2000.0)
        self.assertTrue(info["vulkan_available"])
        self.assertTrue(info["nvml_available"])
        self.assertGreater(info["ram"]["total_bytes"], 0)
        self.assertGreater(info["cpu"]["physical_cores"], 0)

        primary = info["primary_gpu"]
        self.assertIsNotNone(primary)
        self.assertEqual(primary["vendor"], "nvidia")
        self.assertIn("5060 Ti", primary["name"])
        self.assertEqual(primary["sm_arch"], "sm_120")
        self.assertGreaterEqual(primary["driver_version_float"], 572.61)
        self.assertGreater(primary["dedicated_vram_bytes"], 15 * hardware.GIB)
        self.assertGreater(primary["usable_vram_gib"], 0.0)
        self.assertIn("vulkan", primary)
        self.assertTrue(primary["vulkan"]["extensions"]["VK_EXT_memory_budget"])

        profile = info["profile"]
        self.assertTrue(profile["nvfp4_hardware_capable"])
        self.assertFalse(profile["nvfp4_supported"])
        self.assertTrue(any(h["quant"] == "NVFP4" for h in profile["hidden_quants"]))
        self.assertNotIn("--sage-attn", profile["auto_flags"])
        self.assertTrue(profile["fp8_native"])
        self.assertTrue(profile["cuda12_eligible"])
        self.assertEqual(profile["recommended_pack"], "cuda12")

        # CUDA 12 enables --sage-attn but keeps NVFP4 hidden until v2.0 Diffusers
        cuda_prof = hardware.compute_policy_profile(primary, active_backend="cuda12")
        self.assertIn("--sage-attn", cuda_prof["auto_flags"])
        self.assertFalse(cuda_prof["nvfp4_supported"])
        self.assertTrue(any(h["quant"] == "NVFP4" for h in cuda_prof["hidden_quants"]))

        # Diffusers sidecar enables NVFP4 on Blackwell sm_120
        diff_prof = hardware.compute_policy_profile(primary, active_backend="diffusers")
        self.assertTrue(diff_prof["nvfp4_supported"])
        self.assertNotIn("--sage-attn", diff_prof["auto_flags"])

    def test_igpu_only_laptop_profile(self) -> None:
        igpu = {
            "vendor": "intel",
            "name": "Intel Iris Xe Graphics",
            "is_igpu": True,
            "is_high_mem_apu": False,
            "dedicated_vram_gib": 0.5,
            "shared_system_gib": 7.6,
        }
        usable = hardware.compute_usable_vram_gib(igpu, ram_avail_gib=10.0)
        self.assertEqual(usable, round(0.75 * 7.6 - hardware.SDCPP_RUNTIME_MARGIN_GIB, 2))
        self.assertEqual(usable, 5.05)

        prof = hardware.compute_policy_profile(igpu, active_backend="vulkan")
        self.assertEqual(prof["auto_env"].get("GGML_VK_MAX_NODES_PER_SUBMIT"), "1")
        self.assertNotIn("--sage-attn", prof["auto_flags"])
        self.assertFalse(prof["nvfp4_supported"])
        self.assertTrue(any(h["quant"] == "NVFP4" for h in prof["hidden_quants"]))

    def test_policy_classification_profiles(self) -> None:
        ada = hardware.compute_policy_profile(
            {
                "vendor": "nvidia",
                "name": "NVIDIA GeForce RTX 4070",
                "compute_major": 8,
                "compute_minor": 9,
                "driver_version_float": 572.61,
                "dedicated_vram_gib": 12.0,
            }
        )
        self.assertFalse(ada["nvfp4_supported"])
        self.assertTrue(ada["fp8_native"])
        self.assertTrue(any(h["quant"] == "NVFP4" for h in ada["hidden_quants"]))

        ampere = hardware.compute_policy_profile(
            {
                "vendor": "nvidia",
                "name": "NVIDIA GeForce RTX 3060",
                "compute_major": 8,
                "compute_minor": 6,
                "driver_version_float": 575.0,
                "dedicated_vram_gib": 12.0,
            }
        )
        self.assertFalse(ampere["nvfp4_supported"])
        self.assertFalse(ampere["fp8_native"])

        arc = hardware.compute_policy_profile(
            {
                "vendor": "intel",
                "name": "Intel Arc B580 Graphics",
                "is_igpu": False,
                "dedicated_vram_gib": 12.0,
            }
        )
        self.assertEqual(arc["auto_env"].get("GGML_VK_MAX_NODES_PER_SUBMIT"), "32")

        igpu = hardware.compute_policy_profile(
            {
                "vendor": "intel",
                "name": "Intel Iris Xe Graphics",
                "is_igpu": True,
                "dedicated_vram_gib": 0.5,
                "shared_system_gib": 8.0,
            }
        )
        self.assertEqual(igpu["auto_env"].get("GGML_VK_MAX_NODES_PER_SUBMIT"), "1")


class TestWindowsJobObject(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows-only test")
    def test_extended_limit_struct_size_x64(self) -> None:
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual(
                ctypes.sizeof(job_object.JOBOBJECT_EXTENDED_LIMIT_INFORMATION), 144
            )

    @unittest.skipUnless(sys.platform == "win32", "Windows-only test")
    def test_hard_kill_parent_terminates_child(self) -> None:
        parent_code = textwrap.dedent(
            f"""
            import sys, time
            sys.path.insert(0, {str(ROOT)!r})
            from reel.job_object import WindowsJobObject

            job = WindowsJobObject()
            child = job.spawn([sys.executable, "-c", "import time; time.sleep(60)"])
            print(f"CHILD_PID={{child.pid}}", flush=True)
            time.sleep(60)
            """
        )
        parent = subprocess.Popen(
            [sys.executable, "-c", parent_code],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=job_object.CREATE_NO_WINDOW,
        )
        child_pid = None
        try:
            assert parent.stdout is not None
            line = parent.stdout.readline().strip()
            self.assertTrue(line.startswith("CHILD_PID="), f"Unexpected output: {line!r}")
            child_pid = int(line.split("=", 1)[1])
            self.assertTrue(_is_pid_alive_windows(child_pid), "Child should be alive before parent kill")

            # Hard TerminateProcess on parent (no finally / no cleanup runs).
            parent.kill()
            parent.wait(timeout=5)

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and _is_pid_alive_windows(child_pid):
                time.sleep(0.05)

            self.assertFalse(
                _is_pid_alive_windows(child_pid),
                f"Zombie child process {child_pid} survived parent kill!",
            )
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=5)
            for stream in (parent.stdout, parent.stderr):
                if stream is not None:
                    stream.close()
            if child_pid is not None and _is_pid_alive_windows(child_pid):
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                h = k32.OpenProcess(1, 0, child_pid)
                if h:
                    k32.TerminateProcess(ctypes.c_void_p(h), 1)
                    k32.CloseHandle(ctypes.c_void_p(h))


class TestEngineManager(unittest.TestCase):
    def test_manifest_valid_digests(self) -> None:
        mgr = engine_manager.EngineManager()
        self.assertEqual(mgr.pinned_tag, "master-1278-f5917dd")
        for backend in ("vulkan", "cuda12", "rocm10", "cpu"):
            spec = mgr.manifest["backends"][backend]
            self.assertTrue(spec["archives"])
            for archive in spec["archives"]:
                self.assertRegex(archive["sha256"], re.compile(r"^[0-9a-f]{64}$"))
                self.assertTrue(archive["url"].startswith("https://"))
                self.assertGreater(archive["size_bytes"], 0)

    def test_ab_slot_swap_and_rollback_on_probe_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = engine_manager.EngineManager(root_dir=root)
            slot_a_exe = mgr.engines_dir / "vulkan" / "slot_a" / "sd-server.exe"
            slot_a_exe.parent.mkdir(parents=True, exist_ok=True)
            slot_a_exe.write_bytes(b"v1")
            mgr._promote_slot("vulkan", "slot_a", slot_a_exe)
            self.assertEqual(mgr._choose_inactive_slot("vulkan"), "slot_b")

            fake_zip = root / "fake.zip"
            fake_zip.write_bytes(b"zip")

            def _fake_download(url, dest_path, expected_sha256, progress_cb=None):
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(b"zip")
                return dest_path

            def _fake_extract(archives, slot_dir):
                slot_dir.mkdir(parents=True, exist_ok=True)
                exe = slot_dir / "sd-server.exe"
                exe.write_bytes(b"v2")
                return exe

            # Probe failure must preserve slot_a as active.
            with mock.patch.object(engine_manager, "_download_with_resume", side_effect=_fake_download), \
                 mock.patch.object(mgr, "_extract_archives_to_slot", side_effect=_fake_extract), \
                 mock.patch.object(mgr, "probe_executable", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    mgr.ensure_engine("vulkan", force_reinstall=True)
            self.assertEqual(mgr.get_active_state()["backends"]["vulkan"]["slot"], "slot_a")

            # Probe success promotes slot_b atomically.
            with mock.patch.object(engine_manager, "_download_with_resume", side_effect=_fake_download), \
                 mock.patch.object(mgr, "_extract_archives_to_slot", side_effect=_fake_extract), \
                 mock.patch.object(mgr, "probe_executable", return_value={"http_status": 200}):
                promoted = mgr.ensure_engine("vulkan", force_reinstall=True)
            self.assertEqual(promoted.parent.name, "slot_b")
            self.assertEqual(mgr.get_active_state()["backends"]["vulkan"]["slot"], "slot_b")


if __name__ == "__main__":
    unittest.main()
