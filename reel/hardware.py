# SPDX-License-Identifier: MIT
"""Zero-dependency Windows 11 ctypes hardware prober for GHostReeL.

Queries System RAM/CPU (kernel32.dll), physical GPU adapters (dxgi.dll),
NVIDIA compute capability & live dedicated VRAM (nvml.dll / nvcuda.dll),
and Vulkan heap budgets/extensions (vulkan-1.dll) with zero subprocess calls.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

GIB = 1024 ** 3
WINDOWS_DWM_UI_OVERHEAD_GIB = 0.75
SDCPP_RUNTIME_MARGIN_GIB = 0.65

VENDOR_MAP = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x8086: "intel",
}

DXGI_ADAPTER_FLAG_SOFTWARE = 2
VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 1
VK_STRUCTURE_TYPE_APPLICATION_INFO = 0
VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 = 1000059006
VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT = 1000237000
VK_API_VERSION_1_2 = (1 << 22) | (2 << 12)

TARGET_VK_EXTENSIONS = (
    "VK_EXT_memory_budget",
    "VK_KHR_cooperative_matrix",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_8bit_storage",
)


def _bytes_to_gib(value: int) -> float:
    return round(max(0, int(value)) / GIB, 2)


def _parse_driver_float(version_str: str) -> Optional[float]:
    if not version_str:
        return None
    match = re.search(r"(\d+\.\d+)", str(version_str))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _probe_cpu_and_ram() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Query System RAM and physical CPU core count via kernel32.dll."""
    logical_cores = os.cpu_count() or 1
    physical_cores = logical_cores
    ram: Dict[str, Any] = {
        "total_bytes": 0,
        "avail_bytes": 0,
        "total_pagefile_bytes": 0,
        "avail_pagefile_bytes": 0,
        "total_gib": 0.0,
        "avail_gib": 0.0,
        "memory_load_pct": 0,
    }

    if sys.platform != "win32":
        return {"physical_cores": physical_cores, "logical_cores": logical_cores}, ram

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        k32 = ctypes.windll.kernel32
        ms = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
        if k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            total = int(ms.ullTotalPhys)
            avail = int(ms.ullAvailPhys)
            ram.update(
                {
                    "total_bytes": total,
                    "avail_bytes": avail,
                    "total_pagefile_bytes": int(ms.ullTotalPageFile),
                    "avail_pagefile_bytes": int(ms.ullAvailPageFile),
                    "total_gib": _bytes_to_gib(total),
                    "avail_gib": _bytes_to_gib(avail),
                    "memory_load_pct": int(ms.dwMemoryLoad),
                }
            )
    except Exception:
        pass

    try:
        k32 = ctypes.windll.kernel32
        size = ctypes.c_ulong(0)
        k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
        if size.value > 0:
            buf = ctypes.create_string_buffer(size.value)
            if k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
                count = 0
                offset = 0
                raw = buf.raw[: size.value]
                while offset + 8 <= len(raw):
                    rel = ctypes.c_uint32.from_buffer_copy(raw, offset).value
                    entry_size = ctypes.c_uint32.from_buffer_copy(raw, offset + 4).value
                    if entry_size == 0:
                        break
                    if rel == 0:
                        count += 1
                    offset += entry_size
                if count > 0:
                    physical_cores = max(1, min(128, count))
    except Exception:
        pass

    return {"physical_cores": physical_cores, "logical_cores": logical_cores}, ram


def _com_method(obj_ptr: ctypes.c_void_p, slot: int, restype: Any, *argtypes: Any) -> Any:
    vtable = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return proto(vtable[slot])


def _com_release(obj_ptr: Optional[ctypes.c_void_p]) -> None:
    if obj_ptr and obj_ptr.value:
        try:
            release = _com_method(obj_ptr, 2, ctypes.c_ulong)
            release(obj_ptr)
        except Exception:
            pass


def _is_high_mem_apu(name: str, dedicated_bytes: int) -> bool:
    lowered = name.lower()
    if dedicated_bytes > 16 * GIB:
        return True
    return any(
        token in lowered
        for token in ("8060s", "8050s", "strix halo", "ryzen ai max")
    )


def _probe_dxgi_adapters(total_ram_bytes: int) -> List[Dict[str, Any]]:
    """Enumerate physical GPU adapters via dxgi.dll COM vtable."""
    if sys.platform != "win32":
        return []

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", ctypes.c_uint32),
            ("Data2", ctypes.c_uint16),
            ("Data3", ctypes.c_uint16),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class _LUID(ctypes.Structure):
        _fields_ = [
            ("LowPart", ctypes.c_uint32),
            ("HighPart", ctypes.c_int32),
        ]

    class _DXGI_ADAPTER_DESC1(ctypes.Structure):
        _fields_ = [
            ("Description", ctypes.c_wchar * 128),
            ("VendorId", ctypes.c_uint32),
            ("DeviceId", ctypes.c_uint32),
            ("SubSysId", ctypes.c_uint32),
            ("Revision", ctypes.c_uint32),
            ("DedicatedVideoMemory", ctypes.c_size_t),
            ("DedicatedSystemMemory", ctypes.c_size_t),
            ("SharedSystemMemory", ctypes.c_size_t),
            ("AdapterLuid", _LUID),
            ("Flags", ctypes.c_uint32),
        ]

    # IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
    iid_factory1 = _GUID(
        0x770AAE78,
        0xF26F,
        0x4DBA,
        (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
    )

    adapters: List[Dict[str, Any]] = []
    factory = ctypes.c_void_p(None)
    try:
        dxgi = ctypes.WinDLL("dxgi.dll")
        create_factory1 = dxgi.CreateDXGIFactory1
        create_factory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        create_factory1.restype = ctypes.c_long
        hr = create_factory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
        if hr != 0 or not factory.value:
            return []

        enum_adapters1 = _com_method(
            factory, 12, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
        )
        index = 0
        while True:
            adapter = ctypes.c_void_p(None)
            hr = enum_adapters1(factory, index, ctypes.byref(adapter))
            index += 1
            if hr != 0 or not adapter.value:
                break
            try:
                get_desc1 = _com_method(
                    adapter, 10, ctypes.c_long, ctypes.POINTER(_DXGI_ADAPTER_DESC1)
                )
                desc = _DXGI_ADAPTER_DESC1()
                if get_desc1(adapter, ctypes.byref(desc)) != 0:
                    continue
                if int(desc.Flags) & DXGI_ADAPTER_FLAG_SOFTWARE:
                    continue

                vendor_id = int(desc.VendorId)
                device_id = int(desc.DeviceId)
                dedicated_bytes = int(desc.DedicatedVideoMemory)
                shared_bytes = int(desc.SharedSystemMemory)
                name = str(desc.Description).strip()
                high_mem_apu = _is_high_mem_apu(name, dedicated_bytes)
                is_igpu = (
                    not high_mem_apu
                    and dedicated_bytes <= 4 * GIB
                    and (total_ram_bytes > 0 and shared_bytes >= 0.4 * total_ram_bytes)
                )
                luid_hex = f"{int(desc.AdapterLuid.HighPart) & 0xFFFFFFFF:08x}-{int(desc.AdapterLuid.LowPart):08x}"

                adapters.append(
                    {
                        "name": name,
                        "vendor": VENDOR_MAP.get(vendor_id, "unknown"),
                        "vendor_id": f"0x{vendor_id:04X}",
                        "device_id": f"0x{device_id:04X}",
                        "_vendor_int": vendor_id,
                        "_device_int": device_id,
                        "adapter_luid": luid_hex,
                        "dedicated_vram_bytes": dedicated_bytes,
                        "dedicated_vram_gib": _bytes_to_gib(dedicated_bytes),
                        "shared_system_bytes": shared_bytes,
                        "shared_system_gib": _bytes_to_gib(shared_bytes),
                        "is_igpu": is_igpu,
                        "is_high_mem_apu": high_mem_apu,
                    }
                )
            finally:
                _com_release(adapter)
    except Exception:
        return []
    finally:
        _com_release(factory)

    return adapters


def _load_windows_dll(names: List[str]) -> Optional[ctypes.CDLL]:
    for name in names:
        try:
            return ctypes.WinDLL(name)
        except OSError:
            continue
    return None


def _probe_cuda_driver_version_fallback() -> Optional[int]:
    nvcuda = _load_windows_dll(["nvcuda.dll"])
    if nvcuda is None:
        return None
    try:
        cu_ver = nvcuda.cuDriverGetVersion
        cu_ver.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu_ver.restype = ctypes.c_int
        ver = ctypes.c_int(0)
        if cu_ver(ctypes.byref(ver)) == 0 and ver.value > 0:
            return int(ver.value)
    except Exception:
        pass
    return None


def _probe_nvml() -> Dict[str, Any]:
    """Query NVIDIA driver version, CUDA version, SM arch, and live VRAM via nvml.dll."""
    result: Dict[str, Any] = {
        "available": False,
        "driver_version": None,
        "driver_version_float": None,
        "cuda_driver_version": None,
        "devices": [],
    }
    if sys.platform != "win32":
        return result

    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    nvml = _load_windows_dll(
        [
            "nvml.dll",
            str(sys_root / "System32" / "nvml.dll"),
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ]
    )
    if nvml is None:
        fallback_cuda = _probe_cuda_driver_version_fallback()
        if fallback_cuda is not None:
            result["cuda_driver_version"] = fallback_cuda
        return result

    class _nvmlMemory_t(ctypes.Structure):
        _fields_ = [
            ("total", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("used", ctypes.c_ulonglong),
        ]

    class _nvmlMemory_v2_t(ctypes.Structure):
        _fields_ = [
            ("version", ctypes.c_uint),
            ("total", ctypes.c_ulonglong),
            ("reserved", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("used", ctypes.c_ulonglong),
        ]

    initialized = False
    try:
        init_fn = nvml.nvmlInit_v2
        init_fn.restype = ctypes.c_int
        if init_fn() != 0:
            return result
        initialized = True
        result["available"] = True

        try:
            drv_fn = nvml.nvmlSystemGetDriverVersion
            drv_fn.argtypes = [ctypes.c_char_p, ctypes.c_uint]
            drv_fn.restype = ctypes.c_int
            buf = ctypes.create_string_buffer(80)
            if drv_fn(buf, len(buf)) == 0:
                drv_str = buf.value.decode("utf-8", errors="replace").strip()
                result["driver_version"] = drv_str
                result["driver_version_float"] = _parse_driver_float(drv_str)
        except Exception:
            pass

        try:
            cuda_fn = nvml.nvmlSystemGetCudaDriverVersion_v2
            cuda_fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
            cuda_fn.restype = ctypes.c_int
            cuda_ver = ctypes.c_int(0)
            if cuda_fn(ctypes.byref(cuda_ver)) == 0 and cuda_ver.value > 0:
                result["cuda_driver_version"] = int(cuda_ver.value)
        except Exception:
            pass
        if result["cuda_driver_version"] is None:
            result["cuda_driver_version"] = _probe_cuda_driver_version_fallback()

        count = ctypes.c_uint(0)
        count_fn = nvml.nvmlDeviceGetCount_v2
        count_fn.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        count_fn.restype = ctypes.c_int
        if count_fn(ctypes.byref(count)) != 0:
            return result

        get_handle = nvml.nvmlDeviceGetHandleByIndex_v2
        get_handle.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        get_handle.restype = ctypes.c_int

        get_name = nvml.nvmlDeviceGetName
        get_name.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
        get_name.restype = ctypes.c_int

        get_cc = getattr(nvml, "nvmlDeviceGetCudaComputeCapability", None)
        if get_cc is not None:
            get_cc.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            get_cc.restype = ctypes.c_int

        get_mem_v2 = getattr(nvml, "nvmlDeviceGetMemoryInfo_v2", None)
        if get_mem_v2 is not None:
            get_mem_v2.argtypes = [ctypes.c_void_p, ctypes.POINTER(_nvmlMemory_v2_t)]
            get_mem_v2.restype = ctypes.c_int

        get_mem_v1 = getattr(nvml, "nvmlDeviceGetMemoryInfo", None)
        if get_mem_v1 is not None:
            get_mem_v1.argtypes = [ctypes.c_void_p, ctypes.POINTER(_nvmlMemory_t)]
            get_mem_v1.restype = ctypes.c_int

        for idx in range(int(count.value)):
            handle = ctypes.c_void_p(None)
            if get_handle(idx, ctypes.byref(handle)) != 0 or not handle.value:
                continue

            name_buf = ctypes.create_string_buffer(128)
            name = ""
            if get_name(handle, name_buf, len(name_buf)) == 0:
                name = name_buf.value.decode("utf-8", errors="replace").strip()

            major = ctypes.c_int(0)
            minor = ctypes.c_int(0)
            sm_arch: Optional[str] = None
            cc_major: Optional[int] = None
            cc_minor: Optional[int] = None
            if get_cc is not None and get_cc(handle, ctypes.byref(major), ctypes.byref(minor)) == 0:
                cc_major = int(major.value)
                cc_minor = int(minor.value)
                sm_arch = f"sm_{cc_major}{cc_minor}"

            total_b = 0
            free_b = 0
            used_b = 0
            reserved_b = 0
            mem_ok = False
            if get_mem_v2 is not None:
                mem2 = _nvmlMemory_v2_t()
                mem2.version = (2 << 24) | ctypes.sizeof(_nvmlMemory_v2_t)
                if get_mem_v2(handle, ctypes.byref(mem2)) == 0:
                    total_b = int(mem2.total)
                    free_b = int(mem2.free)
                    used_b = int(mem2.used)
                    reserved_b = int(mem2.reserved)
                    mem_ok = True
            if not mem_ok and get_mem_v1 is not None:
                mem1 = _nvmlMemory_t()
                if get_mem_v1(handle, ctypes.byref(mem1)) == 0:
                    total_b = int(mem1.total)
                    free_b = int(mem1.free)
                    used_b = int(mem1.used)

            result["devices"].append(
                {
                    "index": idx,
                    "name": name,
                    "compute_major": cc_major,
                    "compute_minor": cc_minor,
                    "sm_arch": sm_arch,
                    "total_bytes": total_b,
                    "free_bytes": free_b,
                    "used_bytes": used_b,
                    "reserved_bytes": reserved_b,
                    "total_gib": _bytes_to_gib(total_b),
                    "free_gib": _bytes_to_gib(free_b),
                    "used_gib": _bytes_to_gib(used_b),
                }
            )
    except Exception:
        pass
    finally:
        if initialized:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass

    return result


def _probe_vulkan() -> Dict[str, Any]:
    """Query Vulkan physical devices, live heap budgets, and extensions via vulkan-1.dll."""
    result: Dict[str, Any] = {
        "available": False,
        "devices": [],
    }
    if sys.platform != "win32":
        return result

    vk = _load_windows_dll(["vulkan-1.dll"])
    if vk is None:
        return result

    class _VkApplicationInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_int32),
            ("pNext", ctypes.c_void_p),
            ("pApplicationName", ctypes.c_char_p),
            ("applicationVersion", ctypes.c_uint32),
            ("pEngineName", ctypes.c_char_p),
            ("engineVersion", ctypes.c_uint32),
            ("apiVersion", ctypes.c_uint32),
        ]

    class _VkInstanceCreateInfo(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_int32),
            ("pNext", ctypes.c_void_p),
            ("flags", ctypes.c_uint32),
            ("pApplicationInfo", ctypes.POINTER(_VkApplicationInfo)),
            ("enabledLayerCount", ctypes.c_uint32),
            ("ppEnabledLayerNames", ctypes.POINTER(ctypes.c_char_p)),
            ("enabledExtensionCount", ctypes.c_uint32),
            ("ppEnabledExtensionNames", ctypes.POINTER(ctypes.c_char_p)),
        ]

    class _VkExtensionProperties(ctypes.Structure):
        _fields_ = [
            ("extensionName", ctypes.c_char * 256),
            ("specVersion", ctypes.c_uint32),
        ]

    class _VkMemoryType(ctypes.Structure):
        _fields_ = [
            ("propertyFlags", ctypes.c_uint32),
            ("heapIndex", ctypes.c_uint32),
        ]

    class _VkMemoryHeap(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint64),
            ("flags", ctypes.c_uint32),
            ("_pad", ctypes.c_uint32),
        ]

    class _VkPhysicalDeviceMemoryProperties(ctypes.Structure):
        _fields_ = [
            ("memoryTypeCount", ctypes.c_uint32),
            ("memoryTypes", _VkMemoryType * 32),
            ("memoryHeapCount", ctypes.c_uint32),
            ("memoryHeaps", _VkMemoryHeap * 16),
        ]

    class _VkPhysicalDeviceMemoryBudgetPropertiesEXT(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_int32),
            ("pNext", ctypes.c_void_p),
            ("heapBudget", ctypes.c_uint64 * 16),
            ("heapUsage", ctypes.c_uint64 * 16),
        ]

    class _VkPhysicalDeviceMemoryProperties2(ctypes.Structure):
        _fields_ = [
            ("sType", ctypes.c_int32),
            ("pNext", ctypes.c_void_p),
            ("memoryProperties", _VkPhysicalDeviceMemoryProperties),
        ]

    instance = ctypes.c_void_p(None)
    try:
        vk_create_inst = vk.vkCreateInstance
        vk_create_inst.argtypes = [
            ctypes.POINTER(_VkInstanceCreateInfo),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        vk_create_inst.restype = ctypes.c_int32

        vk_destroy_inst = vk.vkDestroyInstance
        vk_destroy_inst.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        vk_destroy_inst.restype = None

        app_info = _VkApplicationInfo(
            sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pNext=None,
            pApplicationName=b"GHostReeL",
            applicationVersion=1,
            pEngineName=b"GHostReeL",
            engineVersion=1,
            apiVersion=VK_API_VERSION_1_2,
        )
        create_info = _VkInstanceCreateInfo(
            sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pNext=None,
            flags=0,
            pApplicationInfo=ctypes.pointer(app_info),
            enabledLayerCount=0,
            ppEnabledLayerNames=None,
            enabledExtensionCount=0,
            ppEnabledExtensionNames=None,
        )

        if vk_create_inst(ctypes.byref(create_info), None, ctypes.byref(instance)) != 0:
            return result
        if not instance.value:
            return result

        result["available"] = True

        enum_devs = vk.vkEnumeratePhysicalDevices
        enum_devs.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        enum_devs.restype = ctypes.c_int32

        dev_count = ctypes.c_uint32(0)
        if enum_devs(instance, ctypes.byref(dev_count), None) != 0 or dev_count.value == 0:
            return result

        dev_arr = (ctypes.c_void_p * int(dev_count.value))()
        if enum_devs(instance, ctypes.byref(dev_count), dev_arr) != 0:
            return result

        get_props = vk.vkGetPhysicalDeviceProperties
        get_props.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        get_props.restype = None

        enum_exts = vk.vkEnumerateDeviceExtensionProperties
        enum_exts.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_VkExtensionProperties),
        ]
        enum_exts.restype = ctypes.c_int32

        get_mem_props2 = getattr(vk, "vkGetPhysicalDeviceMemoryProperties2", None)
        if get_mem_props2 is not None:
            get_mem_props2.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_VkPhysicalDeviceMemoryProperties2),
            ]
            get_mem_props2.restype = None

        vk_type_names = {
            0: "other",
            1: "integrated_gpu",
            2: "discrete_gpu",
            3: "virtual_gpu",
            4: "cpu",
        }

        for idx in range(int(dev_count.value)):
            phys = dev_arr[idx]
            if not phys:
                continue

            # Raw buffer avoids brittle limits/sparseProperties padding assumptions.
            props_buf = (ctypes.c_ubyte * 1024)()
            get_props(phys, props_buf)
            raw = bytes(props_buf)
            api_ver = ctypes.c_uint32.from_buffer_copy(raw, 0).value
            vendor_id = ctypes.c_uint32.from_buffer_copy(raw, 8).value
            device_id = ctypes.c_uint32.from_buffer_copy(raw, 12).value
            dev_type = ctypes.c_uint32.from_buffer_copy(raw, 16).value
            dev_name = raw[20:276].split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
            api_major = (api_ver >> 22) & 0x7F
            api_minor = (api_ver >> 12) & 0x3FF
            api_patch = api_ver & 0xFFF

            ext_count = ctypes.c_uint32(0)
            present_exts: Dict[str, bool] = {name: False for name in TARGET_VK_EXTENSIONS}
            if enum_exts(phys, None, ctypes.byref(ext_count), None) == 0 and ext_count.value > 0:
                ext_arr = (_VkExtensionProperties * int(ext_count.value))()
                if enum_exts(phys, None, ctypes.byref(ext_count), ext_arr) == 0:
                    all_exts = {
                        ext_arr[e].extensionName.decode("utf-8", errors="ignore")
                        for e in range(int(ext_count.value))
                    }
                    for target_ext in TARGET_VK_EXTENSIONS:
                        present_exts[target_ext] = target_ext in all_exts

            budget_bytes = 0
            usage_bytes = 0
            local_heap_total = 0
            if get_mem_props2 is not None and present_exts.get("VK_EXT_memory_budget"):
                budget_ext = _VkPhysicalDeviceMemoryBudgetPropertiesEXT(
                    sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
                    pNext=None,
                )
                mem_props2 = _VkPhysicalDeviceMemoryProperties2(
                    sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                    pNext=ctypes.cast(ctypes.pointer(budget_ext), ctypes.c_void_p),
                )
                get_mem_props2(phys, ctypes.byref(mem_props2))
                heap_count = min(16, int(mem_props2.memoryProperties.memoryHeapCount))
                for h_idx in range(heap_count):
                    heap = mem_props2.memoryProperties.memoryHeaps[h_idx]
                    if int(heap.flags) & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT:
                        local_heap_total += int(heap.size)
                        budget_bytes += int(budget_ext.heapBudget[h_idx])
                        usage_bytes += int(budget_ext.heapUsage[h_idx])

            free_budget = max(0, budget_bytes - usage_bytes)
            result["devices"].append(
                {
                    "name": dev_name,
                    "vendor_id": vendor_id,
                    "device_id": device_id,
                    "device_type": vk_type_names.get(int(dev_type), "other"),
                    "api_version": f"{api_major}.{api_minor}.{api_patch}",
                    "extensions": present_exts,
                    "device_local_total_bytes": local_heap_total,
                    "heap_budget_bytes": budget_bytes,
                    "heap_usage_bytes": usage_bytes,
                    "heap_free_bytes": free_budget,
                    "heap_budget_gib": _bytes_to_gib(budget_bytes),
                    "heap_usage_gib": _bytes_to_gib(usage_bytes),
                    "heap_free_gib": _bytes_to_gib(free_budget),
                }
            )
    except Exception:
        pass
    finally:
        if instance.value:
            try:
                vk.vkDestroyInstance(instance, None)
            except Exception:
                pass

    return result


def compute_usable_vram_gib(gpu: Dict[str, Any], ram_avail_gib: float = 0.0) -> float:
    """Calculate realistic Windows 11 sd.cpp usable VRAM ceiling in GiB."""
    if bool(gpu.get("is_igpu")) and not bool(gpu.get("is_high_mem_apu")):
        shared_gib = float(gpu.get("shared_system_gib") or 0.0)
        base_pool = (
            min(shared_gib, ram_avail_gib) if ram_avail_gib > 0.0 else shared_gib
        )
        return round(max(0.0, 0.75 * base_pool - SDCPP_RUNTIME_MARGIN_GIB), 2)

    total_gib = float(gpu.get("dedicated_vram_gib") or 0.0)
    free_gib = float(gpu.get("free_vram_gib") if "free_vram_gib" in gpu else total_gib)
    return round(
        max(
            0.0,
            min(free_gib, total_gib - WINDOWS_DWM_UI_OVERHEAD_GIB)
            - SDCPP_RUNTIME_MARGIN_GIB,
        ),
        2,
    )


def compute_policy_profile(
    primary_gpu: Optional[Dict[str, Any]],
    active_backend: str = "vulkan",
) -> Dict[str, Any]:
    """Compute backend, quantization, and runtime flag policy for a GPU adapter."""
    backend = str(active_backend or "vulkan").strip().lower()
    if primary_gpu is None:
        return {
            "tier_label": "CPU Only",
            "active_backend": backend,
            "default_backend": "cpu",
            "recommended_pack": "cpu",
            "cuda12_eligible": False,
            "cuda13_eligible": False,
            "rocm10_eligible": False,
            "nvfp4_hardware_capable": False,
            "nvfp4_supported": False,
            "fp8_native": False,
            "recommended_quants": ["Q4_K_M", "Q3_K_M"],
            "hidden_quants": [
                {"quant": "NVFP4", "reason": "Requires NVIDIA RTX 50-series Blackwell GPU."},
                {"quant": "FP8", "reason": "No compatible GPU detected."},
            ],
            "auto_flags": ["--attn-type", "auto"],
            "auto_env": {},
        }

    vendor = str(primary_gpu.get("vendor") or "unknown").lower()
    name = str(primary_gpu.get("name") or "")
    name_l = name.lower()
    is_igpu = bool(primary_gpu.get("is_igpu"))
    is_high_mem_apu = bool(primary_gpu.get("is_high_mem_apu"))
    total_gib = float(primary_gpu.get("dedicated_vram_gib") or 0.0)
    cc_major = primary_gpu.get("compute_major")
    cc_minor = primary_gpu.get("compute_minor")
    drv_float = primary_gpu.get("driver_version_float")
    sm_val = (
        int(cc_major) * 10 + int(cc_minor)
        if cc_major is not None and cc_minor is not None
        else None
    )

    if vendor == "nvidia":
        cuda12_ok = bool(drv_float is not None and drv_float >= 572.61)
        cuda13_ok = bool(drv_float is not None and drv_float >= 580.0)
        sage_ok = bool(backend == "cuda12" and sm_val is not None and sm_val >= 75)
        auto_flags = ["--attn-type", "auto"]
        if sage_ok:
            auto_flags.append("--sage-attn")

        if sm_val is not None and sm_val >= 120:
            nvfp4_ok = bool(backend == "diffusers")
            hidden: List[Dict[str, str]] = []
            if not nvfp4_ok:
                hidden.append(
                    {
                        "quant": "NVFP4",
                        "reason": (
                            "Requires optional v2.0 Diffusers sidecar on RTX 50-series Blackwell."
                            if cuda13_ok
                            else "Requires v2.0 Diffusers sidecar and NVIDIA Driver 580.00+ on RTX 50-series Blackwell."
                        ),
                    }
                )
            return {
                "tier_label": f"NVIDIA Blackwell (sm_{cc_major}{cc_minor})",
                "active_backend": backend,
                "default_backend": "vulkan",
                "recommended_pack": "cuda12" if cuda12_ok else "vulkan",
                "cuda12_eligible": cuda12_ok,
                "cuda13_eligible": cuda13_ok,
                "rocm10_eligible": False,
                "nvfp4_hardware_capable": True,
                "nvfp4_supported": nvfp4_ok,
                "fp8_native": True,
                "recommended_quants": ["int8_convrot", "FP8", "BF16", "Q8_0"],
                "hidden_quants": hidden,
                "auto_flags": auto_flags,
                "auto_env": {},
            }
        if sm_val is not None and sm_val >= 89:
            return {
                "tier_label": f"NVIDIA Ada (sm_{cc_major}{cc_minor})",
                "active_backend": backend,
                "default_backend": "vulkan",
                "recommended_pack": "cuda12" if cuda12_ok else "vulkan",
                "cuda12_eligible": cuda12_ok,
                "cuda13_eligible": cuda13_ok,
                "rocm10_eligible": False,
                "nvfp4_hardware_capable": False,
                "nvfp4_supported": False,
                "fp8_native": True,
                "recommended_quants": ["int8_convrot", "FP8", "Q8_0", "Q4_K_M"],
                "hidden_quants": [
                    {
                        "quant": "NVFP4",
                        "reason": "Requires RTX 50-series Blackwell; INT8/FP8 is faster and sharper on RTX 40-series.",
                    }
                ],
                "auto_flags": auto_flags,
                "auto_env": {},
            }
        return {
            "tier_label": (
                f"NVIDIA Ampere/Turing (sm_{cc_major}{cc_minor})"
                if sm_val is not None
                else "NVIDIA GPU"
            ),
            "active_backend": backend,
            "default_backend": "vulkan",
            "recommended_pack": "cuda12" if cuda12_ok else "vulkan",
            "cuda12_eligible": cuda12_ok,
            "cuda13_eligible": cuda13_ok,
            "rocm10_eligible": False,
            "nvfp4_hardware_capable": False,
            "nvfp4_supported": False,
            "fp8_native": False,
            "recommended_quants": ["int8_convrot", "Q4_K_M", "Q8_0"],
            "hidden_quants": [
                {
                    "quant": "NVFP4",
                    "reason": "Requires RTX 50-series Blackwell.",
                },
                {
                    "quant": "FP8",
                    "reason": "Native FP8 Tensor Cores require RTX 40-series (sm_89) or newer.",
                },
            ],
            "auto_flags": auto_flags,
            "auto_env": {},
        }

    if vendor == "amd":
        rdna_modern = is_high_mem_apu or any(
            tok in name_l for tok in ("rx 7", "rx 9", "8060s", "8050s", "radeon 780m", "radeon 880m", "radeon 890m")
        )
        if rdna_modern:
            flags = ["--attn-type", "auto", "--conv-direct", "auto"]
            env: Dict[str, str] = {}
            if is_high_mem_apu:
                env["GGML_VK_MAX_NODES_PER_SUBMIT"] = "1"
            return {
                "tier_label": "AMD Strix Halo APU" if is_high_mem_apu else "AMD RDNA 3/4",
                "active_backend": backend,
                "default_backend": "vulkan",
                "recommended_pack": "rocm10",
                "cuda12_eligible": False,
                "cuda13_eligible": False,
                "rocm10_eligible": True,
                "nvfp4_hardware_capable": False,
                "nvfp4_supported": False,
                "fp8_native": "rx 9" in name_l,
                "recommended_quants": ["Q4_K_M", "Q8_0", "int8_convrot"],
                "hidden_quants": [
                    {
                        "quant": "NVFP4",
                        "reason": "Requires NVIDIA RTX 50-series Blackwell.",
                    }
                ],
                "auto_flags": flags,
                "auto_env": env,
            }
        return {
            "tier_label": "AMD Legacy (Vulkan)",
            "active_backend": backend,
            "default_backend": "vulkan",
            "recommended_pack": "vulkan",
            "cuda12_eligible": False,
            "cuda13_eligible": False,
            "rocm10_eligible": False,
            "nvfp4_hardware_capable": False,
            "nvfp4_supported": False,
            "fp8_native": False,
            "recommended_quants": ["Q4_K_M", "Q3_K_M"],
            "hidden_quants": [
                {"quant": "NVFP4", "reason": "Requires NVIDIA RTX 50-series Blackwell."},
                {"quant": "FP8", "reason": "Not supported on legacy AMD GPUs."},
            ],
            "auto_flags": ["--attn-type", "auto"],
            "auto_env": {},
        }

    if vendor == "intel" and not is_igpu:
        return {
            "tier_label": "Intel Arc Discrete",
            "active_backend": backend,
            "default_backend": "vulkan",
            "recommended_pack": "vulkan",
            "cuda12_eligible": False,
            "cuda13_eligible": False,
            "rocm10_eligible": False,
            "nvfp4_hardware_capable": False,
            "nvfp4_supported": False,
            "fp8_native": False,
            "recommended_quants": ["Q4_K_M", "Q8_0", "int8_convrot"],
            "hidden_quants": [
                {"quant": "NVFP4", "reason": "Requires NVIDIA RTX 50-series Blackwell."},
            ],
            "auto_flags": ["--attn-type", "auto"],
            "auto_env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "32"},
        }

    if is_igpu:
        shared_gib = float(primary_gpu.get("shared_system_gib") or total_gib or 0.0)
        cap_gib = round(max(1.0, shared_gib * 0.75), 1)
        return {
            "tier_label": "Integrated GPU (UMA)",
            "active_backend": backend,
            "default_backend": "vulkan",
            "recommended_pack": "vulkan",
            "cuda12_eligible": False,
            "cuda13_eligible": False,
            "rocm10_eligible": False,
            "nvfp4_hardware_capable": False,
            "nvfp4_supported": False,
            "fp8_native": False,
            "recommended_quants": ["Q4_K_M", "Q3_K_M"],
            "hidden_quants": [
                {"quant": "NVFP4", "reason": "Requires NVIDIA RTX 50-series Blackwell."},
                {"quant": "14B/22B Video", "reason": "Hidden behind Advanced / Slow toggle on integrated GPUs."},
            ],
            "auto_flags": ["--attn-type", "auto", "--max-vram", f"{cap_gib}"],
            "auto_env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "1"},
        }

    return {
        "tier_label": "Generic GPU (Vulkan)",
        "active_backend": backend,
        "default_backend": "vulkan",
        "recommended_pack": "vulkan",
        "cuda12_eligible": False,
        "cuda13_eligible": False,
        "rocm10_eligible": False,
        "nvfp4_hardware_capable": False,
        "nvfp4_supported": False,
        "fp8_native": False,
        "recommended_quants": ["Q4_K_M", "Q3_K_M"],
        "hidden_quants": [
            {"quant": "NVFP4", "reason": "Requires NVIDIA RTX 50-series Blackwell."},
        ],
        "auto_flags": ["--attn-type", "auto"],
        "auto_env": {},
    }


def _select_primary_gpu(gpus: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not gpus:
        return None

    def _sort_key(g: Dict[str, Any]) -> Tuple[int, int]:
        if not g.get("is_igpu") and not g.get("is_high_mem_apu"):
            rank = 3
        elif g.get("is_high_mem_apu"):
            rank = 2
        else:
            rank = 1
        return (rank, int(g.get("dedicated_vram_bytes") or 0))

    return max(gpus, key=_sort_key)


def probe_hardware(active_backend: str = "vulkan") -> Dict[str, Any]:
    """Run full zero-dependency hardware probe and return JSON-serializable dict."""
    t0 = time.perf_counter()

    cpu, ram = _probe_cpu_and_ram()
    ram_avail_gib = float(ram.get("avail_gib") or 0.0)
    dxgi_adapters = _probe_dxgi_adapters(int(ram.get("total_bytes") or 0))
    nvml = _probe_nvml()
    vulkan = _probe_vulkan()

    gpus: List[Dict[str, Any]] = []
    nvidia_dxgi_idx = 0
    for adapter in dxgi_adapters:
        gpu = dict(adapter)
        vendor_int = gpu.pop("_vendor_int", 0)
        device_int = gpu.pop("_device_int", 0)

        # Merge NVML telemetry onto matching NVIDIA DXGI adapter
        if gpu["vendor"] == "nvidia" and nvml["devices"]:
            matched_nv = next(
                (
                    d
                    for d in nvml["devices"]
                    if d["name"].lower() and d["name"].lower() in gpu["name"].lower()
                ),
                None,
            )
            if matched_nv is None and nvidia_dxgi_idx < len(nvml["devices"]):
                matched_nv = nvml["devices"][nvidia_dxgi_idx]
            nvidia_dxgi_idx += 1

            if matched_nv is not None:
                gpu["driver_version"] = nvml["driver_version"]
                gpu["driver_version_float"] = nvml["driver_version_float"]
                gpu["cuda_driver_version"] = nvml["cuda_driver_version"]
                gpu["compute_major"] = matched_nv["compute_major"]
                gpu["compute_minor"] = matched_nv["compute_minor"]
                gpu["sm_arch"] = matched_nv["sm_arch"]
                if matched_nv["total_bytes"] > 0:
                    gpu["dedicated_vram_bytes"] = matched_nv["total_bytes"]
                    gpu["dedicated_vram_gib"] = matched_nv["total_gib"]
                gpu["free_vram_bytes"] = matched_nv["free_bytes"]
                gpu["free_vram_gib"] = matched_nv["free_gib"]
                gpu["used_vram_bytes"] = matched_nv["used_bytes"]
                gpu["used_vram_gib"] = matched_nv["used_gib"]

        # Merge Vulkan telemetry by (vendorID, deviceID)
        matched_vk = next(
            (
                v
                for v in vulkan["devices"]
                if v["vendor_id"] == vendor_int and v["device_id"] == device_int
            ),
            None,
        )
        if matched_vk is not None:
            gpu["vulkan"] = {
                "api_version": matched_vk["api_version"],
                "device_type": matched_vk["device_type"],
                "extensions": matched_vk["extensions"],
                "heap_budget_bytes": matched_vk["heap_budget_bytes"],
                "heap_usage_bytes": matched_vk["heap_usage_bytes"],
                "heap_free_bytes": matched_vk["heap_free_bytes"],
                "heap_budget_gib": matched_vk["heap_budget_gib"],
                "heap_usage_gib": matched_vk["heap_usage_gib"],
                "heap_free_gib": matched_vk["heap_free_gib"],
            }
            if "free_vram_bytes" not in gpu and matched_vk["heap_free_bytes"] > 0:
                gpu["free_vram_bytes"] = matched_vk["heap_free_bytes"]
                gpu["free_vram_gib"] = matched_vk["heap_free_gib"]

        gpu["usable_vram_gib"] = compute_usable_vram_gib(gpu, ram_avail_gib)
        gpus.append(gpu)

    primary = _select_primary_gpu(gpus)
    profile = compute_policy_profile(primary, active_backend=active_backend)
    probe_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "platform": sys.platform,
        "probe_ms": probe_ms,
        "cpu": cpu,
        "ram": ram,
        "vulkan_available": bool(vulkan["available"]),
        "nvml_available": bool(nvml["available"]),
        "gpus": gpus,
        "primary_gpu": primary,
        "profile": profile,
    }


def main() -> int:
    print(json.dumps(probe_hardware(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
