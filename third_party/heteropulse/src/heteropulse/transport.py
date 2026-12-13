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

"""Framed messages over TCP.

A frame is a fixed prefix, the JSON header from :mod:`heteropulse.codec` and
the buffers it references, back to back::

    b"HPLS" | u8 version | u8 flags | u16 n_buffers | u32 header_len
            | u64 buffer_len * n_buffers | header | buffers

With the ``STRIPED`` flag the buffers do not follow on the same socket: a
:class:`StripedConnection` sends them over its data streams instead.

Requests and replies use the same frame. A reply that is a dict with an
``"error"`` key reports an exception on the far side, and
:meth:`Connection.request` raises it as :class:`RemoteError`.
"""

from __future__ import annotations

import contextlib
import functools
import os
import socket
import struct
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, NamedTuple, Optional, Sequence

import numpy as np

from . import codec

#: First bytes of every frame.
MAGIC = b"HPLS"
#: Version of the frame layout above.
VERSION = 1
#: Most buffers one frame can reference.
MAX_BUFFERS = 0xFFFF
#: Largest frame, header and buffers together, a connection accepts by default.
DEFAULT_MAX_FRAME_BYTES = 16 << 30
#: Largest frame a server reads from a peer that has not finished its handshake.
HANDSHAKE_MAX_FRAME_BYTES = 1 << 20
#: Keepalive and user-timeout settings of every connection: a peer that
#: vanishes without closing (powered off, partitioned) breaks the connection
#: after about ``KEEPALIVE_IDLE_S + USER_TIMEOUT_S`` instead of Linux's two
#: hours, so a server frees what a lost client held.
KEEPALIVE_IDLE_S = 60
KEEPALIVE_INTERVAL_S = 10
KEEPALIVE_COUNT = 6
USER_TIMEOUT_S = 120

#: Whether this platform can ask for immediate ACKs (``TCP_QUICKACK``, Linux).
HAS_QUICKACK = hasattr(socket, "TCP_QUICKACK")

_STRIPED = 0x01
_PREFIX = struct.Struct("<4sBBHI")
_MAX_HEADER_BYTES = 64 << 20


def _iov_max() -> int:
    try:
        value = os.sysconf("SC_IOV_MAX")
    except (AttributeError, ValueError, OSError):
        return 16
    return min(value, 1024) if value > 0 else 16


_IOV_MAX = _iov_max()


class ConnectionClosed(ConnectionError):
    """The peer closed the connection cleanly, between two frames."""


class RemoteError(RuntimeError):
    """An exception raised on the far side of a connection.

    Attributes:
        remote_type: The exception's class name on the far side.
        remote_message: Its message.
        remote_traceback: Its formatted traceback, possibly empty.
    """

    def __init__(self, remote_type: str, message: str, remote_traceback: str = ""):
        self.remote_type = remote_type
        self.remote_message = message
        self.remote_traceback = remote_traceback
        detail = (
            f"\n--- remote traceback ---\n{remote_traceback}"
            if remote_traceback
            else ""
        )
        super().__init__(f"remote {remote_type}: {message}{detail}")


def error_reply(exc: BaseException) -> dict:
    """Build the reply that reports ``exc`` to the peer.

    Call it inside the ``except`` block that caught ``exc``.
    """
    return {
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    }


def parse_address(address: str) -> tuple[str, int]:
    """Split ``"host:port"`` (or ``"[v6-host]:port"``) into its parts.

    Raises:
        ValueError: If ``address`` lacks a host or a numeric port.
    """
    host, sep, port = str(address).rpartition(":")
    if not sep or not host or not port.isdigit():
        raise ValueError(f"expected an address of the form host:port, got {address!r}")
    return host.strip("[]"), int(port)


def configure_socket(sock: socket.socket) -> None:
    """Set the options every HeteroPulse TCP connection uses.

    Requests are small and latency-bound, so Nagle's algorithm is off, and
    keepalive probes with a user timeout bound how long a dead peer holds the
    connection (see ``KEEPALIVE_IDLE_S``). Buffer sizes are left to the
    kernel, whose autotuning setting them would switch off.
    """
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    # macOS names the idle option TCP_KEEPALIVE; TCP_USER_TIMEOUT is Linux only.
    idle = getattr(socket, "TCP_KEEPIDLE", getattr(socket, "TCP_KEEPALIVE", None))
    for option, value in (
        (idle, KEEPALIVE_IDLE_S),
        (getattr(socket, "TCP_KEEPINTVL", None), KEEPALIVE_INTERVAL_S),
        (getattr(socket, "TCP_KEEPCNT", None), KEEPALIVE_COUNT),
        (getattr(socket, "TCP_USER_TIMEOUT", None), USER_TIMEOUT_S * 1000),
    ):
        if option is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, option, value)


class _Frame(NamedTuple):
    """An encoded frame: what precedes the buffers, and the buffers."""

    head: bytes
    buffers: list[memoryview]
    striped: bool

    @property
    def payload_bytes(self) -> int:
        return sum(buf.nbytes for buf in self.buffers)


def _prepare(obj: Any, striped: Optional[Callable[[int], bool]] = None) -> _Frame:
    """Encode ``obj`` into a frame without touching a socket.

    Everything that can reject a value happens here, so a value that cannot be
    sent leaves the connection usable.

    Args:
        obj: The value to send.
        striped: Decides from the payload size whether to stripe the buffers.
    """
    header, buffers = codec.encode(obj)
    if len(buffers) > MAX_BUFFERS:
        raise ValueError(
            f"a frame references at most {MAX_BUFFERS} buffers, this one has "
            f"{len(buffers)}"
        )
    if len(header) > _MAX_HEADER_BYTES:
        raise ValueError(
            f"the frame header is {len(header)} bytes, the limit is {_MAX_HEADER_BYTES}"
        )
    views = [_byte_view(buf) for buf in buffers]
    lengths = [view.nbytes for view in views]
    use_stripes = bool(striped and striped(sum(lengths)))
    head = (
        _PREFIX.pack(
            MAGIC, VERSION, _STRIPED if use_stripes else 0, len(views), len(header)
        )
        + struct.pack(f"<{len(lengths)}Q", *lengths)
        + header
    )
    return _Frame(head, views, use_stripes)


def _byte_view(buf) -> memoryview:
    view = memoryview(buf)
    return view if view.ndim == 1 and view.itemsize == 1 else view.cast("B")


def _write(sock: socket.socket, frame: _Frame) -> int:
    """Send a frame's head, and its buffers unless they are striped."""
    _sendall(sock, [memoryview(frame.head)] + ([] if frame.striped else frame.buffers))
    return len(frame.head) + (0 if frame.striped else frame.payload_bytes)


def _sendall(sock: socket.socket, views: list[memoryview]) -> None:
    """Write ``views`` back to back in as few system calls as the kernel takes.

    One ``sendmsg`` hands the kernel the whole frame, so with Nagle off a
    small frame leaves as few segments as its size needs, not one per buffer.
    """
    pending = [view for view in views if view.nbytes]
    i = 0
    while i < len(pending):
        sent = sock.sendmsg(pending[i : i + _IOV_MAX])
        while sent:
            size = pending[i].nbytes
            if sent < size:
                pending[i] = pending[i][sent:]
                break
            sent -= size
            i += 1


def _recvall(
    sock: socket.socket,
    views: list[memoryview],
    eof_ok: bool = False,
    quickack: bool = False,
) -> bool:
    """Fill ``views`` from the socket, scattering each read across them.

    With ``quickack``, every read first asks the kernel to acknowledge
    arriving data at once; see :class:`Connection`.

    Returns:
        ``False`` if ``eof_ok`` is set and the peer closed before sending a
        byte, ``True`` once every view is full.

    Raises:
        ConnectionError: If the stream ends before the views are full.
    """
    pending = [view for view in views if view.nbytes]
    total = sum(view.nbytes for view in pending)
    received = 0
    i = 0
    while i < len(pending):
        if quickack:
            # Linux leaves quick-ACK mode on its own, so it is re-armed each read.
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
        n = sock.recvmsg_into(pending[i : i + _IOV_MAX])[0]
        if n == 0:
            if received == 0 and eof_ok:
                return False
            raise ConnectionError(
                f"connection closed mid-frame ({received} of {total} bytes read)"
            )
        received += n
        while n:
            size = pending[i].nbytes
            if n < size:
                pending[i] = pending[i][n:]
                break
            n -= size
            i += 1
    return True


def _read_head(
    sock: socket.socket, max_frame_bytes: int, quickack: bool = False
) -> tuple[bool, tuple[int, ...], bytes, int]:
    """Read a frame up to its buffers.

    Returns:
        Whether the buffers are striped, their lengths, the header, and the
        bytes read so far.
    """
    prefix = bytearray(_PREFIX.size)
    if not _recvall(sock, [memoryview(prefix)], eof_ok=True, quickack=quickack):
        raise ConnectionClosed("the peer closed the connection")
    magic, version, flags, n_buffers, header_len = _PREFIX.unpack(prefix)
    if magic != MAGIC:
        raise ConnectionError(
            f"the peer does not speak the HeteroPulse protocol (frame starts with "
            f"{bytes(prefix[:4])!r}, expected {MAGIC!r})"
        )
    if version != VERSION:
        raise ConnectionError(
            f"the peer sends frame version {version}, this process reads {VERSION}"
        )
    if header_len > min(_MAX_HEADER_BYTES, max_frame_bytes):
        raise ConnectionError(
            f"frame header of {header_len} bytes exceeds the limit of "
            f"{min(_MAX_HEADER_BYTES, max_frame_bytes)}"
        )
    rest = bytearray(8 * n_buffers + header_len)
    _recvall(sock, [memoryview(rest)], quickack=quickack)
    lengths = struct.unpack_from(f"<{n_buffers}Q", rest)
    read = _PREFIX.size + len(rest)
    if read + sum(lengths) > max_frame_bytes:
        raise ConnectionError(
            f"frame of {read + sum(lengths)} bytes exceeds the limit of "
            f"{max_frame_bytes}"
        )
    return bool(flags & _STRIPED), lengths, bytes(rest[8 * n_buffers :]), read


def _allocate(lengths: Sequence[int]) -> list[memoryview]:
    # One allocation per buffer, so a decoded array keeps only its own bytes
    # alive and starts aligned. numpy.empty skips the zero fill of bytearray.
    return [memoryview(np.empty(length, dtype=np.uint8)) for length in lengths]


def send_message(sock: socket.socket, obj: Any) -> int:
    """Write ``obj`` to ``sock`` as one frame and return the bytes sent."""
    return _write(sock, _prepare(obj))


def recv_message(
    sock: socket.socket,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    quickack: bool = False,
) -> tuple[Any, int]:
    """Read one frame and return the decoded value and its size in bytes.

    A peer that closes the connection between frames raises
    :class:`ConnectionClosed`, a ``ConnectionError`` subclass.

    Args:
        sock: The socket to read.
        max_frame_bytes: Refuse a larger frame before allocating for it.
        quickack: Acknowledge arriving data at once; Linux only.

    Raises:
        ConnectionError: If the stream ends mid-frame, does not carry this
            protocol, holds a frame over the limit, or holds a frame meant for
            a striped connection.
    """
    striped, lengths, header, read = _read_head(sock, max_frame_bytes, quickack)
    if striped:
        raise ConnectionError("received a striped frame on a single-stream connection")
    buffers = _allocate(lengths)
    _recvall(sock, buffers, quickack=quickack)
    return codec.decode(header, buffers), read + sum(lengths)


class Connection:
    """One TCP connection carrying framed requests and replies.

    Not thread-safe: one request is in flight at a time. A failure that can
    leave a frame half written or half read (a timeout, a reset, a malformed
    frame) closes the connection, and every later call raises
    ``ConnectionError`` naming that failure, so a late reply is never taken for
    the answer to the next request. A value that cannot be encoded raises
    before anything is sent and leaves the connection usable.

    ``quickack`` makes every read ask the kernel to acknowledge arriving data
    at once (``TCP_QUICKACK``). It suits a client whose replies are
    latency-bound and follow pauses of a few to a few tens of milliseconds:
    after such a pause Linux delays its ACKs, and a reply of a few hundred
    kilobytes then stalls waiting for them, taking twice or three times as
    long. It does nothing where the platform lacks the option.

    Args:
        sock: A connected socket.
        peer: How errors name the far side.
        max_frame_bytes: The largest frame :meth:`recv` accepts.
        quickack: Acknowledge arriving data at once; Linux TCP only.

    Attributes:
        bytes_sent: Bytes written so far.
        bytes_received: Bytes read so far.
        quickack: Whether reads ask for immediate ACKs.
    """

    def __init__(
        self,
        sock: socket.socket,
        peer: str,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        quickack: bool = False,
    ) -> None:
        self.sock = sock
        self.peer = peer
        self.max_frame_bytes = max_frame_bytes
        self.bytes_sent = 0
        self.bytes_received = 0
        self.quickack = quickack and _quickack_works(sock)
        self._closed = False
        self._failure: Optional[str] = None

    @property
    def closed(self) -> bool:
        """Whether the connection was closed, by :meth:`close` or a failure."""
        return self._closed

    def send(self, obj: Any) -> None:
        """Send one frame."""
        self._check_open()
        frame = self._prepare(obj)
        with self._closing_on_failure():
            self.bytes_sent += self._write(frame)

    def recv(self) -> Any:
        """Receive one frame."""
        self._check_open()
        with self._closing_on_failure():
            obj, size = self._read()
        self.bytes_received += size
        return obj

    def request(self, obj: Any) -> Any:
        """Send ``obj`` and return the reply.

        Raises:
            RemoteError: If the peer replied with an error.
        """
        self.send(obj)
        reply = self.recv()
        if isinstance(reply, dict) and "error" in reply:
            error = reply["error"]
            raise RemoteError(
                error["type"], error["message"], error.get("traceback", "")
            )
        return reply

    def close(self) -> None:
        """Close the socket. Idempotent."""
        self._closed = True
        with contextlib.suppress(OSError):
            self.sock.close()

    def _prepare(self, obj: Any) -> _Frame:
        return _prepare(obj)

    def _write(self, frame: _Frame) -> int:
        return _write(self.sock, frame)

    def _read(self) -> tuple[Any, int]:
        return recv_message(self.sock, self.max_frame_bytes, self.quickack)

    def _check_open(self) -> None:
        if self._closed:
            reason = f" after {self._failure}" if self._failure else ""
            raise ConnectionError(f"the connection to {self.peer} is closed{reason}")

    @contextlib.contextmanager
    def _closing_on_failure(self):
        try:
            yield
        except ConnectionClosed:
            self._failure = "the peer closed it"
            self.close()
            raise
        except BaseException as exc:
            self._failure = f"{type(exc).__name__}: {exc}"
            self.close()
            raise


class StripedConnection(Connection):
    """A connection that moves large frames over several TCP streams at once.

    Every frame's head crosses the control socket. A frame whose buffers add up
    to ``stripe_bytes`` or more sends them as one byte stream cut into one
    contiguous segment per data stream, all moving in parallel, so a network
    that caps the bandwidth of each flow caps each segment rather than the
    frame. Both ends must hold the same data streams in the same order.

    Args:
        sock: The control socket.
        peer: How errors name the far side.
        streams: The data sockets.
        stripe_bytes: The smallest payload worth striping.
        max_frame_bytes: The largest frame :meth:`recv` accepts.
        quickack: Acknowledge arriving data at once, on every socket; see
            :class:`Connection`.
    """

    def __init__(
        self,
        sock: socket.socket,
        peer: str,
        streams: Sequence[socket.socket],
        stripe_bytes: int = 1 << 20,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        quickack: bool = False,
    ) -> None:
        super().__init__(sock, peer, max_frame_bytes, quickack)
        if self.quickack and not all(_quickack_works(s) for s in streams):
            self.quickack = False
        self.streams = list(streams)
        self.stripe_bytes = stripe_bytes
        self._pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                len(self.streams), thread_name_prefix="heteropulse-stripe"
            )
            if self.streams
            else None
        )

    def close(self) -> None:
        """Close the control socket and every stream. Idempotent."""
        super().close()
        for stream in self.streams:
            with contextlib.suppress(OSError):
                stream.close()
        if self._pool is not None:
            self._pool.shutdown(wait=False)

    def _prepare(self, obj: Any) -> _Frame:
        if self._pool is None:
            return _prepare(obj)
        return _prepare(obj, striped=lambda size: size >= self.stripe_bytes)

    def _write(self, frame: _Frame) -> int:
        size = _write(self.sock, frame)
        if not frame.striped:
            return size
        self._each_stream(_sendall, frame.buffers, frame.payload_bytes)
        return size + frame.payload_bytes

    def _read(self) -> tuple[Any, int]:
        striped, lengths, header, read = _read_head(
            self.sock, self.max_frame_bytes, self.quickack
        )
        buffers = _allocate(lengths)
        if not striped:
            _recvall(self.sock, buffers, quickack=self.quickack)
        elif self._pool is None:
            raise ConnectionError("received a striped frame without data streams")
        else:
            self._each_stream(
                functools.partial(_recvall, quickack=self.quickack),
                buffers,
                sum(lengths),
            )
        return codec.decode(header, buffers), read + sum(lengths)

    def _each_stream(self, fn: Callable, views: list[memoryview], total: int) -> None:
        """Run ``fn(stream, segment)`` for every stream's segment, in parallel."""
        count = len(self.streams)
        futures = [
            self._pool.submit(
                fn,
                stream,
                _slice(views, i * total // count, (i + 1) * total // count),
            )
            for i, stream in enumerate(self.streams)
        ]
        for future in futures:
            future.result()


def _slice(views: list[memoryview], start: int, end: int) -> list[memoryview]:
    """Bytes ``[start, end)`` of ``views`` taken as one byte stream, as views."""
    out = []
    offset = 0
    for view in views:
        lo, hi = max(start, offset), min(end, offset + view.nbytes)
        if lo < hi:
            out.append(view[lo - offset : hi - offset])
        offset += view.nbytes
        if offset >= end:
            break
    return out


def connect(
    address: str,
    connect_timeout_s: float,
    request_timeout_s: Optional[float],
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    quickack: bool = False,
) -> Connection:
    """Open a connection to ``host:port``.

    Args:
        address: The server address.
        connect_timeout_s: How long to wait for the TCP handshake.
        request_timeout_s: How long any later send or receive may block, or
            ``None`` to block indefinitely.
        max_frame_bytes: The largest frame the connection accepts.
        quickack: Acknowledge arriving data at once; see :class:`Connection`.

    Raises:
        ConnectionError: If the server cannot be reached.
    """
    host, port = parse_address(address)
    try:
        sock = socket.create_connection((host, port), timeout=connect_timeout_s)
    except OSError as exc:
        raise ConnectionError(f"cannot connect to {address}: {exc}") from exc
    configure_socket(sock)
    sock.settimeout(request_timeout_s)
    return Connection(sock, address, max_frame_bytes, quickack)


def _quickack_works(sock: socket.socket) -> bool:
    """Whether ``sock`` takes ``TCP_QUICKACK``: a TCP socket on Linux."""
    if not HAS_QUICKACK:
        return False
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 1)
    except OSError:
        return False
    return True
