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

"""Render robosuite simulations on a remote GPU.

:func:`install_remote_render` replaces robosuite's offscreen render context in
the calling process with :class:`RemoteRenderContext`. Physics, observables and
everything robosuite does with the images stay where they are; only
``mjr_render`` and the pixel readback move to the render server. The stand-in
builds the scene exactly as the local context does and sends it, so a frame is
the one the server's GPU would draw for a local simulator.

One connection serves every simulator in a process, and a model crosses the
network only the first time the server sees its visual signature. Tested with
robosuite 1.4.1, the version LIBERO uses.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .. import transport
from .client import RenderSession
from .scene import frame_constants

# robosuite allocates its scenes with this many geoms.
_MAX_GEOM = 1000


@dataclass(frozen=True)
class _Options:
    address: str
    connect_timeout_s: float
    request_timeout_s: Optional[float]
    quickack: bool


_options: Optional[_Options] = None
_session: Optional[RenderSession] = None
_session_pid: Optional[int] = None


def install_remote_render(
    address: str,
    connect_timeout_s: float = 30.0,
    request_timeout_s: Optional[float] = 300.0,
    quickack: bool = False,
) -> None:
    """Make robosuite in this process render on the server at ``address``.

    Call it before the simulator builds its environments: render contexts that
    already exist keep rendering locally. Calling it again with the same
    arguments is a no-op.

    Args:
        address: The render server, as ``host:port``.
        connect_timeout_s: How long to wait for the server to accept.
        request_timeout_s: How long one request may take, including uploading
            a model the server has not seen; ``None`` waits indefinitely.
        quickack: Acknowledge frames at once; see
            :class:`~heteropulse.render.client.RenderSession`.

    Raises:
        RuntimeError: If this process already renders on another server.
    """
    global _options
    transport.parse_address(address)
    options = _Options(
        str(address), float(connect_timeout_s), request_timeout_s, bool(quickack)
    )
    if _options is not None and _options != options:
        raise RuntimeError(
            f"this process already renders on {_options.address}, cannot switch "
            f"to {options.address}"
        )
    _options = options

    from robosuite.utils import binding_utils

    local_context = binding_utils.MjRenderContextOffscreen
    if local_context is RemoteRenderContext:
        return
    # robosuite modules import the class by name, so every loaded module that
    # holds it is repointed, not just the one that defines it.
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if namespace and namespace.get("MjRenderContextOffscreen") is local_context:
            module.MjRenderContextOffscreen = RemoteRenderContext


def renders_remotely(env) -> bool:
    """Report whether a robosuite ``MjSim`` renders remotely.

    ``env`` may be the sim itself, a robosuite env, or wrappers around one. A
    ``False`` after :func:`install_remote_render` means the simulator built its
    render context through a path the install did not reach.
    """
    inner = env
    while not hasattr(inner, "_render_context_offscreen"):
        if hasattr(inner, "sim"):
            inner = inner.sim
        elif hasattr(inner, "env"):
            inner = inner.env
        else:
            return False
    return isinstance(inner._render_context_offscreen, RemoteRenderContext)


def session_times() -> tuple[float, float, float]:
    """Seconds this process has spent in render requests.

    Returns:
        The round trips, the server's share of them, and the drawing part of
        the server's share; see :class:`~.client.RenderSession`.
    """
    if _session is None or _session_pid != os.getpid():
        return 0.0, 0.0, 0.0
    return _session.round_trip_s, _session.server_s, _session.render_s


def current_session() -> RenderSession:
    """This process's render session, opened on first use.

    Raises:
        RuntimeError: If :func:`install_remote_render` was not called.
    """
    global _session, _session_pid
    if _options is None:
        raise RuntimeError(
            "RemoteRenderContext was built before install_remote_render() was "
            "called in this process"
        )
    # A forked child must not share its parent's socket.
    if _session is None or _session_pid != os.getpid():
        _session = RenderSession(
            _options.address,
            _options.connect_timeout_s,
            _options.request_timeout_s,
            quickack=_options.quickack,
        )
        _session_pid = os.getpid()
    return _session


class RemoteRenderContext:
    """Stands in for robosuite's ``MjRenderContextOffscreen``.

    robosuite builds it where it would build the local context, and the
    constructor touches the simulation exactly as the local one does: it runs
    ``sim.forward()`` and registers itself on ``sim``. The camera, visual
    options and scene (``cam``, ``vopt``, ``scn``) live here as they do locally,
    so code that adjusts them keeps working.
    """

    def __init__(self, sim, device_id: int = -1, max_width=640, max_height=480):
        import mujoco

        self.sim = sim
        self.offscreen = True
        self.device_id = device_id
        sim.forward()
        sim.add_render_context(self)
        self.model = sim.model
        self.data = sim.data
        self.scn = mujoco.MjvScene(sim.model._model, maxgeom=_MAX_GEOM)
        self.cam = mujoco.MjvCamera()
        self.cam.fixedcamid = 0
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.vopt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.pert.active = 0
        self.pert.select = 0
        self.pert.skinselect = -1
        self._session = current_session()
        self._signature = self._session.register(sim.model._model)
        self._frame: Optional[tuple[int, int, dict]] = None

    def render(self, width, height, camera_id=None, segmentation=False) -> None:
        """Build the scene for one frame; :meth:`read_pixels` draws it."""
        import mujoco

        if camera_id is not None:
            if camera_id == -1:
                self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            else:
                self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = camera_id
        mujoco.mjv_updateScene(
            self.model._model,
            self.data._data,
            self.vopt,
            self.pert,
            self.cam,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scn,
        )
        flags = (mujoco.mjtRndFlag.mjRND_SEGMENT, mujoco.mjtRndFlag.mjRND_IDCOLOR)
        if segmentation:
            for flag in flags:
                self.scn.flags[flag] = 1
        try:
            self._frame = (int(width), int(height), self._session.pack_scene(self.scn))
        finally:
            if segmentation:
                for flag in flags:
                    self.scn.flags[flag] = 0

    def read_pixels(self, width, height, depth=False, segmentation=False):
        """Draw the last :meth:`render` frame remotely and return its pixels.

        Returns what robosuite's local context returns: the RGB (or
        segmentation) image, paired with the depth image when ``depth`` is set.
        """
        if self._frame is None:
            raise RuntimeError("read_pixels() was called before render()")
        render_width, render_height, scene = self._frame
        rgb, depth_img = self._session.render(
            self._signature,
            scene,
            frame_constants(self.model._model),
            viewport=(render_width, render_height),
            read=(int(width), int(height)),
            depth=depth,
        )
        image = self._segmentation_ids(rgb) if segmentation else rgb
        return (image, depth_img) if depth else image

    def _segmentation_ids(self, rgb: np.ndarray) -> np.ndarray:
        # Same decoding as robosuite 1.4.1's MjRenderContext.read_pixels.
        packed = rgb.astype(np.int32)
        seg_img = packed[:, :, 0] + packed[:, :, 1] * (2**8) + packed[:, :, 2] * (2**16)
        seg_img[seg_img >= (self.scn.ngeom + 1)] = 0
        seg_ids = np.full((self.scn.ngeom + 1, 2), fill_value=-1, dtype=np.int32)
        for i in range(self.scn.ngeom):
            geom = self.scn.geoms[i]
            if geom.segid != -1:
                seg_ids[geom.segid + 1, 0] = geom.objtype
                seg_ids[geom.segid + 1, 1] = geom.objid
        return seg_ids[seg_img]

    def update_offscreen_size(self, width, height) -> None:
        """No-op: the server sizes its buffers for every frame it draws."""

    def upload_texture(self, tex_id) -> None:
        """Refuse runtime texture edits, which the server's copy would miss."""
        raise NotImplementedError(
            "textures changed at runtime cannot be rendered remotely; the server "
            "renders the textures the model had when it was registered"
        )
