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

"""Accept TCP connections in one process and serve them in spawned children.

Both servers in this package listen in a parent process that does no work of
its own: it passes each accepted connection's descriptor to a child over a
Unix socket, with a small JSON note. :class:`Child` is the parent's handle on
a child and :class:`Handovers` the child's end of that socket.
"""

from __future__ import annotations

import collections
import contextlib
import importlib
import json
import logging
import multiprocessing
import os
import socket
import struct
import threading
import time
from typing import Callable, Optional

from . import transport

logger = logging.getLogger(__name__)

_LENGTH = struct.Struct("<I")
# What a child reports to its parent, one byte each.
_RECEIVED = b"r"
_FINISHED = b"d"
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s[%(process)d]: %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    """Log HeteroPulse messages to stderr, unless logging is already set up."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=level, format=_LOG_FORMAT)
    logging.getLogger("heteropulse").setLevel(level)


def listen(host: str, port: int) -> socket.socket:
    """Bind a listening socket; port 0 picks a free one."""
    listener = socket.create_server((host, port), backlog=1024)
    # Lets accept_loop check for a stop request once a second.
    listener.settimeout(1.0)
    return listener


def accept_loop(
    listener: socket.socket,
    on_connection: Callable[[socket.socket, tuple], None],
    stop: Optional[threading.Event] = None,
) -> None:
    """Accept connections and pass each to ``on_connection(sock, peer)``.

    Returns once ``stop`` is set. ``on_connection`` runs on this thread, so it
    must hand slow work to another.
    """
    while stop is None or not stop.is_set():
        try:
            sock, peer = listener.accept()
        except socket.timeout:
            continue
        except OSError as exc:
            # Out of descriptors, for one: back off instead of spinning.
            logger.error(f"accept failed: {exc}")
            time.sleep(0.5)
            continue
        # The descriptor is shared with a child, and so is its blocking mode.
        sock.setblocking(True)
        transport.configure_socket(sock)
        on_connection(sock, peer)


class Child:
    """A spawned child process and the Unix socket that hands it connections.

    The child runs ``function(handovers, *args)``, where ``target`` names the
    function as ``"module:function"``. The module is imported only after
    ``env`` is applied, so a library that picks its GPU on import picks the
    slot's. The child exits once the parent stops it or goes away.

    Args:
        name: The process name.
        target: The function the child runs, as ``"module:function"``.
        args: Further arguments; they must pickle.
        env: Environment variables the child sets first.
        daemon: Make the child a daemon, which cannot start processes.
    """

    def __init__(
        self,
        name: str,
        target: str,
        args: tuple = (),
        env: Optional[dict[str, str]] = None,
        daemon: bool = True,
    ) -> None:
        self.name = name
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._active = 0
        # Handed-over sockets the child has not yet confirmed it holds.
        self._pending: collections.deque[socket.socket] = collections.deque()
        self.ctrl, child_ctrl = socket.socketpair()
        level = logging.getLogger("heteropulse").getEffectiveLevel()
        self.process = multiprocessing.get_context("spawn").Process(
            target=_child_main,
            args=(target, tuple(args), dict(env or {}), child_ctrl, level),
            name=name,
            daemon=daemon,
        )
        self.process.start()
        child_ctrl.close()
        threading.Thread(
            target=self._read_reports, name=f"{name}-reports", daemon=True
        ).start()

    @property
    def active(self) -> int:
        """Connections handed over that the child has not reported finished."""
        with self._lock:
            return self._active

    def is_alive(self) -> bool:
        """Whether the child process is running."""
        return self.process.is_alive()

    def hand_over(self, sock: socket.socket, note: Optional[dict] = None) -> None:
        """Give the child ``sock``, with ``note`` for it to read.

        Takes ownership of ``sock``, also when it raises: this process's copy
        is closed once the child confirms it holds its own. Closing it while
        the descriptor is still in flight can tear the connection down (macOS
        does).
        """
        with self._send_lock:
            with self._lock:
                self._active += 1
                self._pending.append(sock)
            try:
                _send_handover(self.ctrl, sock, note or {})
            except BaseException:
                with self._lock:
                    self._active -= 1
                    # Gone already if the child got it before the send failed.
                    with contextlib.suppress(ValueError):
                        self._pending.remove(sock)
                sock.close()
                raise

    def stop(self, timeout_s: float = 10.0) -> None:
        """End the child: close its socket, wait, then terminate. Idempotent."""
        # Shut down before closing: _read_reports blocks reading this socket,
        # and on Linux a plain close neither wakes it nor ends the child's stream.
        with contextlib.suppress(OSError):
            self.ctrl.shutdown(socket.SHUT_RDWR)
        self.ctrl.close()
        self.process.join(timeout_s)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout_s)
        self._close_pending()

    def _read_reports(self) -> None:
        # The child writes one byte per event: _RECEIVED once it holds a
        # handed-over socket, _FINISHED once it is done with one.
        while True:
            try:
                data = self.ctrl.recv(256)
            except OSError:
                break
            if not data:
                break
            with self._lock:
                for byte in data:
                    if byte == _RECEIVED[0] and self._pending:
                        self._pending.popleft().close()
                    elif byte == _FINISHED[0]:
                        self._active -= 1
        # The child is gone, so nothing in flight will reach it.
        self._close_pending()

    def _close_pending(self) -> None:
        with self._lock:
            while self._pending:
                self._pending.popleft().close()


class Handovers:
    """The child's end of the socket its parent hands connections over."""

    def __init__(self, ctrl: socket.socket) -> None:
        self._ctrl = ctrl
        self._send_lock = threading.Lock()

    def receive(
        self, timeout_s: Optional[float] = None
    ) -> Optional[tuple[socket.socket, dict]]:
        """Wait for the next connection and the parent's note on it.

        Returns:
            The connection and the note, or ``None`` once the parent is gone.

        Raises:
            socket.timeout: If nothing arrives within ``timeout_s``.
        """
        self._ctrl.settimeout(timeout_s)
        try:
            received = _receive_handover(self._ctrl)
        except socket.timeout:
            raise
        except OSError:
            return None
        finally:
            self._ctrl.settimeout(None)
        if received is not None:
            # Lets the parent close its copy.
            self._report(_RECEIVED)
        return received

    def finished(self) -> None:
        """Tell the parent one handed-over connection is done."""
        self._report(_FINISHED)

    def _report(self, event: bytes) -> None:
        with self._send_lock, contextlib.suppress(OSError):
            self._ctrl.sendall(event)


def _send_handover(ctrl: socket.socket, sock: socket.socket, note: dict) -> None:
    body = json.dumps(note).encode()
    message = _LENGTH.pack(len(body)) + body
    # The descriptor rides on the message's first byte; the receiver reads the
    # length with ancillary space and the body without.
    sent = socket.send_fds(ctrl, [message], [sock.fileno()])
    if sent < len(message):
        ctrl.sendall(message[sent:])


def _receive_handover(ctrl: socket.socket) -> Optional[tuple[socket.socket, dict]]:
    data, fds, _flags, _address = socket.recv_fds(ctrl, _LENGTH.size, 1)
    if not data:
        for fd in fds:
            os.close(fd)
        return None
    while len(data) < _LENGTH.size:
        more = ctrl.recv(_LENGTH.size - len(data))
        if not more:
            return None
        data += more
    (length,) = _LENGTH.unpack(data)
    body = b""
    while len(body) < length:
        more = ctrl.recv(length - len(body))
        if not more:
            return None
        body += more
    if not fds:
        raise ConnectionError("a handover arrived without its connection")
    sock = socket.socket(fileno=fds[0])
    sock.settimeout(None)
    return sock, json.loads(body)


def _child_main(
    target: str, args: tuple, env: dict, ctrl: socket.socket, log_level: int
) -> None:
    os.environ.update(env)
    configure_logging(log_level)
    module_name, _, attr = target.partition(":")
    function = getattr(importlib.import_module(module_name), attr)
    function(Handovers(ctrl), *args)
