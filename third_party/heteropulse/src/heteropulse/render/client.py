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

"""A process's connection to a render server."""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

from .. import __version__, transport
from . import PROTOCOL
from .scene import SceneCodec, check_renderable, model_bytes, visual_signature

logger = logging.getLogger(__name__)


class RenderSession:
    """A connection to a render server, shared by every render context of a process.

    Thread-safe. A connection that breaks (the server restarted, its worker
    died, the network reset it) is replaced once per call: the session
    reconnects, registers the call's model again and repeats the call, which
    is safe because drawing a frame changes nothing on the server.

    Args:
        address: The render server, as ``host:port``.
        connect_timeout_s: How long to wait for the server to accept.
        request_timeout_s: How long one request may take, uploading a model
            included; ``None`` waits indefinitely.
        quickack: Acknowledge frames at once (Linux). A simulator renders
            after each physics step, so requests follow pauses of tens of
            milliseconds, after which delayed ACKs can double or triple the
            time a frame takes to arrive; see
            :class:`~heteropulse.transport.Connection`. Off by default.

    Attributes:
        server: What the server reported about itself at the last handshake.
        frames: Frames rendered so far.
        round_trip_s: Total wall time spent in render requests.
        server_s: The part of ``round_trip_s`` spent on the server, from a
            request's arrival to its reply: waiting for the worker's GL
            thread, then drawing.
        render_s: The drawing part of ``server_s``.
        reconnects: Connections replaced after a failure.
    """

    def __init__(
        self,
        address: str,
        connect_timeout_s: float = 30.0,
        request_timeout_s: Optional[float] = 300.0,
        quickack: bool = False,
    ) -> None:
        self.address = address
        self._connect_timeout_s = connect_timeout_s
        self._request_timeout_s = request_timeout_s
        self._quickack = quickack
        self._lock = threading.Lock()
        self._conn: Optional[transport.Connection] = None
        self._models: dict[str, Any] = {}
        self._ready: set[str] = set()
        self._codec: Optional[SceneCodec] = None
        self._bytes_of_old_connections = [0, 0]
        self._closed = False
        self.server: dict = {}
        self.frames = 0
        self.round_trip_s = 0.0
        self.server_s = 0.0
        self.render_s = 0.0
        self.reconnects = 0
        self._connect()

    @property
    def bytes_sent(self) -> int:
        """Bytes this session has written to the server."""
        current = self._conn.bytes_sent if self._conn else 0
        return self._bytes_of_old_connections[0] + current

    @property
    def bytes_received(self) -> int:
        """Bytes this session has read from the server."""
        current = self._conn.bytes_received if self._conn else 0
        return self._bytes_of_old_connections[1] + current

    def register(self, model) -> str:
        """Make sure the server can render ``model`` and return its signature.

        Uploads the compiled model only when the server has no context for its
        visual signature and no other client is already uploading one.
        """
        check_renderable(model)
        signature = visual_signature(model)
        with self._lock:
            self._models[signature] = model
            self._retrying(lambda: self._ensure_registered(signature))
        return signature

    def pack_scene(self, scene) -> dict:
        """Snapshot what the server needs of ``scene`` to draw it."""
        with self._lock:
            if self._codec is None:
                self._codec = SceneCodec()
            return self._codec.pack(scene)

    def render(
        self,
        signature: str,
        scene: dict,
        constants: dict,
        viewport: tuple[int, int],
        read: tuple[int, int],
        depth: bool,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Draw a packed scene and read back its pixels.

        Args:
            signature: The model's signature from :meth:`register`.
            scene: A :meth:`pack_scene` result.
            constants: :func:`~.scene.frame_constants` of the model.
            viewport: The ``(width, height)`` drawn.
            read: The ``(width, height)`` read back from its lower-left corner.
            depth: Whether to read the depth buffer as well.

        Returns:
            The RGB image, ``uint8`` of shape ``(height, width, 3)``, and the
            depth image, ``float32`` of shape ``(height, width)``, or ``None``.
        """
        request = {
            "op": "render",
            "signature": signature,
            "scene": scene,
            "constants": constants,
            "viewport": list(viewport),
            "read": list(read),
            "depth": bool(depth),
        }

        def attempt() -> dict:
            self._ensure_registered(signature)
            return self._conn.request(request)

        with self._lock:
            started = time.perf_counter()
            reply = self._retrying(attempt)
            self.round_trip_s += time.perf_counter() - started
            self.server_s += reply["server_s"]
            self.render_s += reply["render_s"]
            self.frames += 1
        return reply["rgb"], reply["depth"]

    def close(self) -> None:
        """Close the connection for good. Idempotent."""
        with self._lock:
            self._closed = True
            if self._conn is not None:
                self._retire_connection()

    def _connect(self) -> None:
        import mujoco

        conn = transport.connect(
            self.address,
            self._connect_timeout_s,
            self._request_timeout_s,
            quickack=self._quickack,
        )
        try:
            self.server = conn.request(
                {
                    "op": "hello",
                    "protocol": PROTOCOL,
                    "mujoco": mujoco.__version__,
                    "heteropulse": __version__,
                    "client": f"{socket.gethostname()}:{os.getpid()}",
                }
            )
        except BaseException:
            conn.close()
            raise
        self._conn = conn
        # A new connection may land on another worker, which holds other models.
        self._ready.clear()

    def _retire_connection(self) -> None:
        self._bytes_of_old_connections[0] += self._conn.bytes_sent
        self._bytes_of_old_connections[1] += self._conn.bytes_received
        self._conn.close()
        self._conn = None

    def _retrying(self, call: Callable[[], Any]) -> Any:
        """Run ``call``; if the connection fails, reconnect and run it once more."""
        if self._closed:
            raise ConnectionError(f"the render session with {self.address} is closed")
        if self._conn is None or self._conn.closed:
            self._reconnect("the connection was closed")
        try:
            return call()
        except transport.RemoteError:
            raise
        except (ConnectionError, OSError) as exc:
            self._reconnect(f"{type(exc).__name__}: {exc}")
            return call()

    def _reconnect(self, reason: str) -> None:
        logger.warning(
            f"render connection to {self.address} lost ({reason}); reconnecting"
        )
        if self._conn is not None:
            self._retire_connection()
        self._connect()
        self.reconnects += 1

    def _ensure_registered(self, signature: str) -> None:
        if signature in self._ready:
            return
        reply = self._conn.request({"op": "register", "signature": signature})
        if reply["status"] == "need_model":
            reply = self._conn.request(
                {
                    "op": "model",
                    "signature": signature,
                    "mjb": model_bytes(self._models[signature]),
                }
            )
        if reply["status"] != "ready":
            raise RuntimeError(
                f"render server {self.address} did not accept model {signature}: "
                f"{reply}"
            )
        self._ready.add(signature)
