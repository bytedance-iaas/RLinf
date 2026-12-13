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

"""Render MuJoCo scenes for simulators that run on other machines.

    heteropulse-render --port 18990 --gpus 0,1 --procs-per-gpu 2

Clients are :class:`~heteropulse.render.client.RenderSession` instances,
usually behind the robosuite stand-in. The server needs the clients' MuJoCo
version and an NVIDIA driver with EGL, but no simulator, robot or asset files:
a model arrives as a compiled MJB file the first time a client asks for its
visual signature, and is cached in ``--cache-dir`` for the other workers.

The parent process only accepts connections and hands each one to the worker
process holding the fewest. A worker owns one GL context on one GPU; it reads
and answers each connection on a thread of its own and makes every GL call on
its main thread.

The server has no authentication. Bind it to a network only the training
machines can reach.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import os
import queue
import re
import signal
import socket
import tempfile
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .. import __version__, server, transport
from ..devices import DeviceSlot, gpu_slots, inherited_slots
from . import DEFAULT_PORT, PROTOCOL
from .scene import SceneCodec, apply_frame_constants, visual_signature

logger = logging.getLogger(__name__)

# robosuite allocates its scenes with this many geoms.
_MAX_GEOM = 1000
_STATS_INTERVAL_S = 60.0
# Signatures name files in the cache, so nothing else may pass for one.
_SIGNATURE = re.compile(r"[0-9a-f]{32}")


def serve(
    host: str,
    port: int,
    devices: list[DeviceSlot],
    cache_dir: str,
    on_ready: Optional[Callable[[int], None]] = None,
    stop: Optional[threading.Event] = None,
) -> None:
    """Serve render clients until ``stop`` is set or the process is interrupted.

    Args:
        host: Address to bind.
        port: Port to bind; 0 picks a free one.
        devices: One entry per worker process.
        cache_dir: Where compiled models are kept for every worker.
        on_ready: Called with the bound port once the workers are started.
        stop: Set it to make the server shut down.
    """
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    listener = server.listen(host, port)
    workers = [_Worker(i, device, cache) for i, device in enumerate(devices)]
    bound_port = listener.getsockname()[1]
    logger.info(
        f"render server listening on {host}:{bound_port} with {len(workers)} "
        f"workers ({', '.join(w.device.label for w in workers)}), cache {cache}, "
        f"heteropulse {__version__}"
    )
    if on_ready is not None:
        on_ready(bound_port)

    def on_connection(sock: socket.socket, peer: tuple) -> None:
        for worker in workers:
            worker.ensure_running()
        target = min(workers, key=lambda w: w.child.active)
        try:
            target.child.hand_over(sock)
        except OSError as exc:
            logger.error(f"cannot hand {peer} to worker {target.index}: {exc}")

    try:
        server.accept_loop(listener, on_connection, stop)
    finally:
        listener.close()
        for worker in workers:
            worker.child.stop()


class _Worker:
    """A render worker as the parent sees it, restarted when it dies."""

    def __init__(self, index: int, device: DeviceSlot, cache_dir: Path) -> None:
        self.index = index
        self.device = device
        self.cache_dir = cache_dir
        self.child = self._start()

    def _start(self) -> server.Child:
        return server.Child(
            f"heteropulse-render-{self.index}",
            "heteropulse.render.server:_worker_main",
            (self.index, self.device.label, str(self.cache_dir)),
            env=self.device.env,
        )

    def ensure_running(self) -> None:
        if self.child.is_alive():
            return
        logger.error(
            f"worker {self.index} on {self.device.label} exited with code "
            f"{self.child.process.exitcode}; starting a new one"
        )
        self.child.stop()
        self.child = self._start()


def _worker_main(
    handovers: server.Handovers, index: int, device_label: str, cache_dir: str
) -> None:
    # Imported only now: MuJoCo picks its GL backend and EGL device on import,
    # and the parent applied this worker's device environment first.
    import mujoco
    from OpenGL import GL

    gl_context = mujoco.GLContext(64, 64)
    gl_context.make_current()
    gl_renderer = GL.glGetString(GL.GL_RENDERER).decode()
    renderer = _Renderer(index, device_label, Path(cache_dir))
    jobs: queue.Queue = queue.Queue()
    threading.Thread(
        target=_receive_connections,
        args=(handovers, renderer, jobs),
        name="handover",
        daemon=True,
    ).start()
    logger.info(
        f"worker {index} renders on {device_label} with {gl_renderer}, "
        f"MuJoCo {mujoco.__version__}"
    )
    while True:
        job = jobs.get()
        if job is None:
            break
        job()
    gl_context.free()


def _receive_connections(
    handovers: server.Handovers, renderer: _Renderer, jobs: queue.Queue
) -> None:
    connection_ids = itertools.count()
    while True:
        received = handovers.receive()
        if received is None:
            break
        sock, _ = received
        threading.Thread(
            target=_serve_connection,
            args=(sock, next(connection_ids), renderer, jobs, handovers.finished),
            daemon=True,
        ).start()
    # The parent is gone; stop the GL loop so the process exits.
    jobs.put(None)


def _on_gl_thread(jobs: queue.Queue, fn: Callable, *args) -> Any:
    """Run ``fn(*args)`` on the worker's GL thread and return its result."""
    future: Future = Future()

    def job() -> None:
        try:
            future.set_result(fn(*args))
        except BaseException as exc:
            future.set_exception(exc)

    jobs.put(job)
    return future.result()


def _serve_connection(
    sock: socket.socket,
    connection_id: int,
    renderer: _Renderer,
    jobs: queue.Queue,
    finished: Callable[[], None],
) -> None:
    try:
        name = sock.getpeername()
    except OSError:
        name = None
    # A TCP peer is (host, port, ...); anything else gets a number.
    peer = (
        f"{name[0]}:{name[1]}"
        if isinstance(name, tuple)
        else f"connection {connection_id}"
    )
    # Until the client says hello, it gets no room to make this process
    # allocate much.
    conn = transport.Connection(sock, peer, transport.HANDSHAKE_MAX_FRAME_BYTES)
    greeted = False
    # Models this connection has been asked to upload and has not yet.
    claims: set[str] = set()
    try:
        while True:
            try:
                request = conn.recv()
            except transport.ConnectionClosed:
                break
            try:
                if not isinstance(request, dict):
                    raise TypeError(
                        f"a request is a dict, got {type(request).__name__}"
                    )
                if not greeted and request.get("op") != "hello":
                    raise ValueError(
                        f"the first request must be hello, got {request.get('op')!r}"
                    )
                reply = _handle(request, connection_id, claims, renderer, jobs)
            except Exception as exc:
                reply = transport.error_reply(exc)
            conn.send(reply)
            if not greeted:
                if "error" in reply:
                    break
                greeted = True
                conn.max_frame_bytes = transport.DEFAULT_MAX_FRAME_BYTES
    except (ConnectionError, OSError) as exc:
        logger.warning(f"worker {renderer.index} dropped {peer}: {exc}")
    finally:
        for signature in claims:
            _on_gl_thread(jobs, renderer.abandon, signature, connection_id)
        conn.close()
        finished()


def _handle(
    request: dict,
    connection_id: int,
    claims: set[str],
    renderer: _Renderer,
    jobs: queue.Queue,
) -> dict:
    op = request.get("op")
    if op == "render":
        # A frame can wait on the worker's one GL thread behind other
        # connections' frames; that wait is the server's time, not the network's.
        arrived = time.perf_counter()
        reply = _on_gl_thread(jobs, renderer.render, request)
        reply["server_s"] = time.perf_counter() - arrived
        return reply
    if op == "register":
        signature = _checked_signature(request)
        state, waiter = _on_gl_thread(jobs, renderer.lookup, signature, connection_id)
        if state == "wait":
            # Another connection is loading this model; it either installs it
            # or hands the job over to us.
            state = waiter.result()
        if state == "ready":
            return {"status": "ready"}
        claims.add(signature)
        model = renderer.load_cached(signature)
        if model is None:
            return {"status": "need_model"}
        _on_gl_thread(jobs, renderer.install, signature, model)
        claims.discard(signature)
        return {"status": "ready"}
    if op == "model":
        signature = _checked_signature(request)
        if signature not in claims:
            raise RuntimeError(
                f"model {signature} was not requested on this connection"
            )
        model = renderer.store(signature, request["mjb"])
        _on_gl_thread(jobs, renderer.install, signature, model)
        claims.discard(signature)
        return {"status": "ready"}
    if op == "hello":
        return renderer.hello(request)
    raise ValueError(f"unknown request {op!r}")


def _checked_signature(request: dict) -> str:
    signature = request.get("signature")
    if not isinstance(signature, str) or not _SIGNATURE.fullmatch(signature):
        raise ValueError(f"not a visual signature: {signature!r}")
    return signature


class _Context:
    """One model's GPU resources and the scene buffer it is drawn from."""

    def __init__(self, model) -> None:
        import mujoco

        self.model = model
        self.scene = mujoco.MjvScene(model, maxgeom=_MAX_GEOM)
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

    def fit(self, width: int, height: int) -> None:
        """Grow the offscreen buffer the way robosuite's local context does."""
        import mujoco

        if width <= self.con.offWidth and height <= self.con.offHeight:
            return
        vis = self.model.vis.global_
        vis.offwidth = max(width, vis.offwidth)
        vis.offheight = max(height, vis.offheight)
        self.con.free()
        self.con = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_150)


class _Renderer:
    """A worker's contexts and the bookkeeping of models being loaded.

    Every method except :meth:`hello`, :meth:`load_cached` and :meth:`store`
    runs on the GL thread, which is what serializes access to the state.
    """

    def __init__(self, index: int, device_label: str, cache_dir: Path) -> None:
        self.index = index
        self.device_label = device_label
        self.cache_dir = cache_dir
        self.contexts: dict[str, _Context] = {}
        # signature -> connection that has been asked for the model.
        self.claims: dict[str, int] = {}
        # signature -> (connection, future) of registrations waiting on a claim.
        self.waiters: dict[str, list[tuple[int, Future]]] = {}
        self.codec: Optional[SceneCodec] = None
        self._window_start = time.monotonic()
        self._window_frames = 0
        self._window_render_s = 0.0

    def hello(self, request: dict) -> dict:
        import mujoco

        if request.get("protocol") != PROTOCOL:
            raise ValueError(
                f"the client speaks render protocol {request.get('protocol')} "
                f"(heteropulse {request.get('heteropulse')}), this server speaks "
                f"{PROTOCOL} (heteropulse {__version__})"
            )
        if request.get("mujoco") != mujoco.__version__:
            raise ValueError(
                f"the client runs MuJoCo {request.get('mujoco')} and this server "
                f"runs {mujoco.__version__}; both ends must run the same version"
            )
        logger.info(f"worker {self.index} serves {request.get('client')}")
        return {
            "protocol": PROTOCOL,
            "mujoco": mujoco.__version__,
            "heteropulse": __version__,
            "host": socket.gethostname(),
            "worker": self.index,
            "device": self.device_label,
        }

    def lookup(
        self, signature: str, connection_id: int
    ) -> tuple[str, Optional[Future]]:
        if signature in self.contexts:
            return "ready", None
        if signature in self.claims:
            waiter: Future = Future()
            self.waiters.setdefault(signature, []).append((connection_id, waiter))
            return "wait", waiter
        self.claims[signature] = connection_id
        return "claimed", None

    def install(self, signature: str, model) -> None:
        if signature not in self.contexts:
            self.contexts[signature] = _Context(model)
        self.claims.pop(signature, None)
        for _, waiter in self.waiters.pop(signature, []):
            waiter.set_result("ready")

    def abandon(self, signature: str, connection_id: int) -> None:
        if self.claims.get(signature) != connection_id:
            return
        del self.claims[signature]
        waiting = self.waiters.get(signature)
        if waiting:
            next_id, waiter = waiting.pop(0)
            self.claims[signature] = next_id
            waiter.set_result("claimed")

    def load_cached(self, signature: str):
        """The cached model with this signature, or ``None`` if there is none."""
        path = self.cache_dir / f"{signature}.mjb"
        if not path.exists():
            return None
        try:
            return self._load(path, signature)
        except Exception as exc:
            # Dropping the file makes the client upload the model again.
            logger.warning(f"discarding cached {path}: {exc}")
            path.unlink(missing_ok=True)
            return None

    def store(self, signature: str, mjb: np.ndarray):
        """Cache an uploaded model for every worker and load it."""
        final = self.cache_dir / f"{signature}.mjb"
        partial = self.cache_dir / f".{signature}.{os.getpid()}.{threading.get_ident()}"
        try:
            with open(partial, "wb") as f:
                f.write(memoryview(mjb))
            model = self._load(partial, signature)
            os.replace(partial, final)
        finally:
            partial.unlink(missing_ok=True)
        return model

    @staticmethod
    def _load(path: Path, signature: str):
        import mujoco

        model = mujoco.MjModel.from_binary_path(str(path))
        actual = visual_signature(model)
        if actual != signature:
            raise ValueError(
                f"model {path} has visual signature {actual}, expected {signature}"
            )
        return model

    def render(self, request: dict) -> dict:
        import mujoco
        from OpenGL import GL

        started = time.perf_counter()
        context = self.contexts.get(request["signature"])
        if context is None:
            raise KeyError(
                f"model {request['signature']} is not registered with worker "
                f"{self.index}; register it on this connection first"
            )
        width, height = (int(v) for v in request["viewport"])
        read_width, read_height = (int(v) for v in request["read"])
        context.fit(width, height)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, context.con)
        apply_frame_constants(context.con, context.model, request["constants"])
        # mjr_makeContext writes the fog range into the GL context, which every
        # model's context in this worker shares, and mjr_render never sets it.
        GL.glFogf(GL.GL_FOG_START, context.con.fogStart)
        GL.glFogf(GL.GL_FOG_END, context.con.fogEnd)
        if self.codec is None:
            self.codec = SceneCodec()
        self.codec.unpack(request["scene"], context.scene)
        mujoco.mjr_render(
            mujoco.MjrRect(0, 0, width, height), context.scene, context.con
        )
        rgb = np.empty((read_height, read_width, 3), dtype=np.uint8)
        depth = (
            np.empty((read_height, read_width), dtype=np.float32)
            if request["depth"]
            else None
        )
        mujoco.mjr_readPixels(
            rgb=rgb,
            depth=depth,
            viewport=mujoco.MjrRect(0, 0, read_width, read_height),
            con=context.con,
        )
        elapsed = time.perf_counter() - started
        self._record(elapsed)
        return {"rgb": rgb, "depth": depth, "render_s": elapsed}

    def _record(self, render_s: float) -> None:
        self._window_frames += 1
        self._window_render_s += render_s
        window = time.monotonic() - self._window_start
        if window < _STATS_INTERVAL_S:
            return
        logger.info(
            f"worker {self.index} on {self.device_label}: "
            f"{self._window_frames} frames in {window:.0f} s "
            f"({self._window_frames / window:.1f}/s), "
            f"{1e3 * self._window_render_s / self._window_frames:.2f} ms per frame, "
            f"{len(self.contexts)} contexts"
        )
        self._window_start = time.monotonic()
        self._window_frames = 0
        self._window_render_s = 0.0


def _raise_interrupt(_signum, _frame) -> None:
    raise KeyboardInterrupt


def main(argv: Optional[list[str]] = None) -> None:
    """Command-line entry point, ``heteropulse-render``."""
    parser = argparse.ArgumentParser(
        prog="heteropulse-render",
        description="Render MuJoCo scenes for simulators on other machines.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="address to bind")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--gpus",
        help="comma-separated CUDA device ids to render on with EGL; without it, "
        "workers render with the MUJOCO_GL backend this process inherits",
    )
    parser.add_argument("--procs-per-gpu", type=int, default=2)
    parser.add_argument(
        "--procs", type=int, default=1, help="worker processes when --gpus is not given"
    )
    parser.add_argument(
        "--cache-dir",
        default=os.path.join(tempfile.gettempdir(), "heteropulse_render_cache"),
        help="where compiled models are kept",
    )
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument(
        "--version", action="version", version=f"heteropulse {__version__}"
    )
    args = parser.parse_args(argv)
    server.configure_logging(getattr(logging, args.log_level.upper()))
    if args.gpus:
        gpus = [int(gpu) for gpu in args.gpus.split(",")]
        devices = gpu_slots(gpus, args.procs_per_gpu)
    else:
        devices = inherited_slots(args.procs)
    signal.signal(signal.SIGTERM, _raise_interrupt)
    try:
        serve(args.host, args.port, devices, args.cache_dir)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
