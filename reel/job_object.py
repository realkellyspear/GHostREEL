# SPDX-License-Identifier: MIT
"""Windows Job Object supervisor guaranteeing zero zombie child processes."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from typing import Any, Mapping, Optional, Sequence

JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _configure_kernel32() -> Any:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    k32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    k32.SetInformationJobObject.restype = ctypes.c_int
    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k32.AssignProcessToJobObject.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int
    return k32


class WindowsJobObject:
    """Unnamed Windows Job Object configured with KILL_ON_JOB_CLOSE.

    Closing this handle — or crashing/killing the owning Python process —
    instructs the Windows kernel to terminate every assigned child atomically.
    """

    def __init__(self) -> None:
        self._handle: Optional[int] = None
        self._k32: Any = None
        if sys.platform != "win32":
            return

        k32 = _configure_kernel32()
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            err = ctypes.get_last_error()
            raise OSError(err, f"CreateJobObjectW failed (winerror={err})")

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = k32.SetInformationJobObject(
            ctypes.c_void_p(handle),
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            err = ctypes.get_last_error()
            k32.CloseHandle(ctypes.c_void_p(handle))
            raise OSError(err, f"SetInformationJobObject failed (winerror={err})")

        self._k32 = k32
        self._handle = int(handle)

    @property
    def handle(self) -> Optional[int]:
        return self._handle

    def assign_process(self, proc: subprocess.Popen[Any]) -> None:
        """Bind an already-started Popen process to this Job Object."""
        if sys.platform != "win32":
            return
        if not self._handle:
            raise RuntimeError("WindowsJobObject is closed.")
        proc_handle = int(getattr(proc, "_handle", 0))
        if not proc_handle:
            raise RuntimeError("Process does not expose a native Windows handle.")
        ok = self._k32.AssignProcessToJobObject(
            ctypes.c_void_p(self._handle),
            ctypes.c_void_p(proc_handle),
        )
        if not ok:
            err = ctypes.get_last_error()
            raise OSError(err, f"AssignProcessToJobObject failed (winerror={err})")

    def spawn(
        self,
        cmd: Sequence[str] | str,
        *,
        cwd: Optional[str | os.PathLike[str]] = None,
        env: Optional[Mapping[str, str]] = None,
        stdout: Any = subprocess.PIPE,
        stderr: Any = subprocess.PIPE,
        stdin: Any = subprocess.DEVNULL,
        creationflags: int = 0,
    ) -> subprocess.Popen[Any]:
        """Spawn a child process hidden (CREATE_NO_WINDOW) and assign it to this job."""
        flags = int(creationflags)
        if sys.platform == "win32":
            flags |= CREATE_NO_WINDOW
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdout=stdout,
            stderr=stderr,
            stdin=stdin,
            creationflags=flags,
        )
        if sys.platform == "win32":
            try:
                self.assign_process(proc)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                raise
        return proc

    def close(self) -> None:
        """Close the job handle, atomically terminating all assigned children."""
        if self._handle and self._k32 is not None:
            handle = self._handle
            self._handle = None
            self._k32.CloseHandle(ctypes.c_void_p(handle))

    def __enter__(self) -> "WindowsJobObject":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
