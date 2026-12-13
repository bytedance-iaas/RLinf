# Copyright 2026 The HeteroPulse Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Which GPU a server's child process runs on."""

from __future__ import annotations

import ctypes
import functools
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

_EGL_CUDA_DEVICE_NV = 0x323A
_MAX_EGL_DEVICES = 64


@dataclass(frozen=True)
class DeviceSlot:
    """A device, as the environment a child process starts with.

    Attributes:
        label: How logs name the device.
        env: Environment variables the child sets before it imports anything,
            for libraries that pick their GPU on import (MuJoCo, CUDA).
    """

    label: str
    env: dict[str, str] = field(default_factory=dict)


def gpu_slots(gpus: list[int], per_gpu: int = 1) -> list[DeviceSlot]:
    """``per_gpu`` slots on each GPU, each pinned to it for CUDA and EGL.

    Args:
        gpus: CUDA device ids, as this process sees them.
        per_gpu: Slots per GPU.
    """
    slots = []
    for gpu in gpus:
        egl_device = egl_device_of(gpu)
        if egl_device is None:
            # Child processes log the renderer they get, which shows whether
            # this guess picked the right GPU.
            logger.warning(
                f"cannot map CUDA device {gpu} to an EGL device; using EGL device "
                f"{gpu}, which is another GPU wherever the two numberings disagree"
            )
            egl_device = gpu
        env = {
            "MUJOCO_GL": "egl",
            "PYOPENGL_PLATFORM": "egl",
            # EGL enumeration ignores CUDA_VISIBLE_DEVICES, so the index stays valid.
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "MUJOCO_EGL_DEVICE_ID": str(egl_device),
            "EGL_DEVICE_ID": str(egl_device),
        }
        label = f"GPU {gpu} (EGL device {egl_device})"
        slots.extend(DeviceSlot(label, env) for _ in range(per_gpu))
    return slots


def inherited_slots(count: int) -> list[DeviceSlot]:
    """Slots that keep whatever GPU and ``MUJOCO_GL`` this process has."""
    label = f"MUJOCO_GL={os.environ.get('MUJOCO_GL', '<unset>')}"
    return [DeviceSlot(label) for _ in range(count)]


def egl_device_of(cuda_device: int) -> Optional[int]:
    """The EGL device index that renders on a CUDA device.

    A CUDA device id addresses the GPUs this process can see, while an EGL
    index addresses every device the driver enumerates; the two disagree
    whenever ``CUDA_VISIBLE_DEVICES`` is set or the driver orders devices
    differently.

    Returns:
        The EGL index, or ``None`` when the driver cannot be queried or does
        not know the device.
    """
    return _egl_index_by_cuda_device().get(int(cuda_device))


@functools.lru_cache(maxsize=None)
def _egl_index_by_cuda_device() -> dict[int, int]:
    """Map each CUDA device id this process can see to its EGL index."""
    try:
        by_ordinal = _query_egl_index_by_cuda_ordinal()
    except (OSError, RuntimeError) as exc:
        logger.debug(f"cannot map CUDA devices to EGL devices: {exc}")
        return {}
    # EGL_CUDA_DEVICE_NV reports the ordinal within CUDA_VISIBLE_DEVICES.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return by_ordinal
    try:
        device_ids = [int(v) for v in visible.split(",")]
    except ValueError:
        # GPUs addressed by UUID have no integer id to map.
        return {}
    return {
        device_ids[ordinal]: egl_index
        for ordinal, egl_index in by_ordinal.items()
        if ordinal < len(device_ids)
    }


def _query_egl_index_by_cuda_ordinal() -> dict[int, int]:
    """Read ``EGL_CUDA_DEVICE_NV`` off every EGL device.

    Goes through ``ctypes`` rather than PyOpenGL, which resolves extension
    entry points on a display, and finding the right display is what the
    device index is for.

    Raises:
        OSError: If ``libEGL.so.1`` cannot be loaded.
        RuntimeError: If the device extensions are missing or the query fails.
    """
    libegl = ctypes.CDLL("libEGL.so.1")
    libegl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    libegl.eglGetProcAddress.restype = ctypes.c_void_p
    device_t = ctypes.c_void_p
    query_devices_ptr = libegl.eglGetProcAddress(b"eglQueryDevicesEXT")
    query_attrib_ptr = libegl.eglGetProcAddress(b"eglQueryDeviceAttribEXT")
    if not query_devices_ptr or not query_attrib_ptr:
        raise RuntimeError(
            "EGL_EXT_device_enumeration and EGL_EXT_device_query are required"
        )
    query_devices = ctypes.CFUNCTYPE(
        ctypes.c_uint,
        ctypes.c_int,
        ctypes.POINTER(device_t),
        ctypes.POINTER(ctypes.c_int),
    )(query_devices_ptr)
    query_attrib = ctypes.CFUNCTYPE(
        ctypes.c_uint, device_t, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)
    )(query_attrib_ptr)
    devices = (device_t * _MAX_EGL_DEVICES)()
    count = ctypes.c_int()
    if not query_devices(_MAX_EGL_DEVICES, devices, ctypes.byref(count)):
        raise RuntimeError("eglQueryDevicesEXT failed")
    by_ordinal = {}
    for egl_index in range(count.value):
        ordinal = ctypes.c_ssize_t(-1)
        if (
            query_attrib(devices[egl_index], _EGL_CUDA_DEVICE_NV, ctypes.byref(ordinal))
            and ordinal.value >= 0
        ):
            by_ordinal[ordinal.value] = egl_index
    return by_ordinal
