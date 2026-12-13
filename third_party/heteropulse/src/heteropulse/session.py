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

"""Sessions: a remote object per client, or one resident object for all.

A client opens a session with :func:`open_session`. The server (:func:`serve`)
starts a process for it on the least busy device slot, builds a handler there,
and passes it every request until the client closes the session or goes away.
Ending the process frees whatever the handler held, a simulator's GPU memory
included.

:func:`serve_resident` serves instead one handler that already exists, from
the calling thread, to one client after another. The handler outlives its
clients and keeps its state between them, which suits a simulator that takes
minutes to build and is used by one training run after another.

A session is one control connection and ``streams`` data connections, which
carry large frames in parallel (see :class:`~heteropulse.transport.StripedConnection`).
A server reads only the first frame of each connection, ``open`` or ``attach``,
and hands the connection to the session it belongs to.

Both ends name an :class:`App`, the request vocabulary their handler and
client share; sessions open only when the two agree. A server started with a
``token`` opens sessions only for clients that present the same token; the
token crosses the network as it is, so it keeps strangers out but is no
secret from someone who can read the traffic.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hmac
import importlib
import logging
import os
import queue
import signal
import socket
import threading
import time
import uuid
from typing import Any, Callable, Optional, Protocol, Sequence

from . import __version__, server, transport
from .devices import DeviceSlot

logger = logging.getLogger(__name__)

#: Version of the open/attach handshake and the request loop around handlers.
PROTOCOL = 1

# How long a server waits for a new connection's first frame.
_FIRST_FRAME_TIMEOUT_S = 30.0


@dataclasses.dataclass(frozen=True)
class App:
    """What the two ends of a session agree on beyond HeteroPulse itself.

    Attributes:
        name: The request vocabulary, such as ``"isaac-lab-env"``.
        version: Its version. Sessions open only between equal versions.
        code: A fingerprint of code both ends must share, such as a hash of
            the sources the handler runs; empty for none.
    """

    name: str
    version: int
    code: str = ""


class Handler(Protocol):
    """What a session serves.

    :func:`serve` builds one per session, in the session's process, by calling
    the factory it was given with the client's open request;
    :func:`serve_resident` is given one that exists.
    """

    def handle(self, request: dict) -> dict:
        """Answer one request; an exception is sent back as the reply."""

    def close(self) -> None:
        """Release what the handler holds; called once, as the handler ends."""


def serve(
    host: str,
    port: int,
    slots: Sequence[DeviceSlot],
    handler: str,
    app: App,
    *,
    token: Optional[str] = None,
    handler_kwargs: Optional[dict] = None,
    max_sessions_per_slot: Optional[int] = None,
    attach_timeout_s: float = 60.0,
    on_ready: Optional[Callable[[int], None]] = None,
    stop: Optional[threading.Event] = None,
) -> None:
    """Serve sessions until ``stop`` is set or the process is interrupted.

    Args:
        host: Address to bind.
        port: Port to bind; 0 picks a free one.
        slots: Devices sessions are placed on. A new session goes to the slot
            with the fewest live sessions of its client's group, then the
            fewest overall.
        handler: ``"module:callable"`` that builds a session's :class:`Handler`
            in its process, called as ``callable(open_request, **handler_kwargs)``.
        app: What clients must match to open a session.
        token: If set, only clients that open their session with the same
            token are served; ``None`` serves every client that reaches the
            port.
        handler_kwargs: Further arguments for the handler factory; they must
            pickle.
        max_sessions_per_slot: Refuse new sessions once every slot holds this
            many; ``None`` for no limit.
        attach_timeout_s: How long a new session waits for its data streams.
        on_ready: Called with the bound port once the server listens.
        stop: Set it to make the server shut down.
    """
    if not slots:
        raise ValueError("serve() needs at least one device slot")
    listener = server.listen(host, port)
    router = _Router(
        list(slots),
        handler,
        dict(handler_kwargs or {}),
        app,
        token,
        max_sessions_per_slot,
        attach_timeout_s,
    )
    bound_port = listener.getsockname()[1]
    labels = ", ".join(slot.label for slot in slots)
    logger.info(
        f"sessions of {app.name} v{app.version} listening on {host}:{bound_port}, "
        f"slots {labels}, {_auth_note(token)}, heteropulse {__version__}"
    )
    if on_ready is not None:
        on_ready(bound_port)

    def on_connection(sock: socket.socket, peer: tuple) -> None:
        # A slow or foreign client must not hold up the others.
        threading.Thread(
            target=router.route, args=(sock, peer), name="route", daemon=True
        ).start()

    try:
        server.accept_loop(listener, on_connection, stop)
    finally:
        listener.close()
        router.stop_all()


def _auth_note(token: Optional[str]) -> str:
    return "token required" if token is not None else "no token"


def _check_compatible(app: App, request: dict) -> None:
    """Refuse an open request from a peer that speaks another protocol or app."""
    if request.get("protocol") != PROTOCOL:
        raise ValueError(
            f"the client speaks session protocol {request.get('protocol')} "
            f"(heteropulse {request.get('heteropulse')}), this server speaks "
            f"{PROTOCOL} (heteropulse {__version__})"
        )
    theirs = request.get("app") or {}
    if (theirs.get("name"), theirs.get("version")) != (app.name, app.version):
        raise ValueError(
            f"the client speaks {theirs.get('name')} v{theirs.get('version')}, "
            f"this server serves {app.name} v{app.version}"
        )
    if request.get("require_same_code", True) and theirs.get("code") != app.code:
        raise ValueError(
            f"{app.name} code differs between the client ({theirs.get('code')}) "
            f"and this server ({app.code}); run the same code on both ends, or "
            "open the session with require_same_code=False"
        )


def _check_token(token: Optional[str], request: dict) -> None:
    """Refuse ``request`` unless it carries ``token``.

    A server without a token accepts every client. The message never repeats
    either token.
    """
    if token is None:
        return
    given = request.get("token")
    if not isinstance(given, str) or not hmac.compare_digest(
        given.encode(), token.encode()
    ):
        raise PermissionError(
            "this server requires a token and the client sent "
            + ("none" if given is None else "another one")
        )


def _read_first_frame(sock: socket.socket) -> dict:
    """Read a connection's first frame, an open or attach request."""
    sock.settimeout(_FIRST_FRAME_TIMEOUT_S)
    request, _ = transport.recv_message(sock, transport.HANDSHAKE_MAX_FRAME_BYTES)
    sock.settimeout(None)
    if not isinstance(request, dict):
        raise TypeError(f"a request is a dict, got {type(request).__name__}")
    return request


def _refuse(sock: socket.socket, peer: tuple, exc: Exception) -> None:
    logger.warning(f"refused {peer[0]}:{peer[1]}: {exc}")
    with contextlib.suppress(OSError):
        transport.send_message(sock, transport.error_reply(exc))
    sock.close()


@dataclasses.dataclass
class _Session:
    session_id: str
    slot: int
    group: str
    child: server.Child


class _Router:
    """Opens sessions and hands each connection to its session's process."""

    def __init__(
        self,
        slots: list[DeviceSlot],
        handler: str,
        handler_kwargs: dict,
        app: App,
        token: Optional[str],
        max_sessions_per_slot: Optional[int],
        attach_timeout_s: float,
    ) -> None:
        self._slots = slots
        self._handler = handler
        self._handler_kwargs = handler_kwargs
        self._app = app
        self._token = token
        self._max_per_slot = max_sessions_per_slot
        self._attach_timeout_s = attach_timeout_s
        self._lock = threading.Lock()
        self._sessions: dict[str, _Session] = {}
        self._next_slot = 0

    def route(self, sock: socket.socket, peer: tuple) -> None:
        try:
            request = _read_first_frame(sock)
            op = request.get("op")
            if op == "open":
                self._open(sock, request)
            elif op == "attach":
                self._attach(sock, request)
            else:
                raise ValueError(f"expected an open or attach request, got {op!r}")
            # Handed over: the session's process owns the socket now.
        except Exception as exc:
            _refuse(sock, peer, exc)

    def _open(self, sock: socket.socket, request: dict) -> None:
        _check_compatible(self._app, request)
        _check_token(self._token, request)
        group = str(request.get("group", ""))
        streams = _stream_count(request)
        session_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._reap()
            slot = self._choose_slot(group)
            child = server.Child(
                f"heteropulse-session-{session_id}",
                "heteropulse.session:_session_main",
                (
                    session_id,
                    self._slots[slot].label,
                    self._handler,
                    self._handler_kwargs,
                    request,
                    self._attach_timeout_s,
                ),
                env=self._slots[slot].env,
                # A handler may start processes of its own; a daemon cannot.
                daemon=False,
            )
            self._sessions[session_id] = _Session(session_id, slot, group, child)
        logger.info(
            f"session {session_id} for {request.get('client')} "
            f"(group {group or '-'}, {streams} streams) on {self._slots[slot].label}"
        )
        child.hand_over(sock, {"kind": "control"})

    def _attach(self, sock: socket.socket, request: dict) -> None:
        _check_token(self._token, request)
        with self._lock:
            session = self._sessions.get(str(request.get("session")))
        if session is None or not session.child.is_alive():
            raise KeyError(f"no open session {request.get('session')!r}")
        session.child.hand_over(
            sock, {"kind": "stream", "index": int(request["stream"])}
        )

    def _choose_slot(self, group: str) -> int:
        count = len(self._slots)
        same, total = [0] * count, [0] * count
        for session in self._sessions.values():
            total[session.slot] += 1
            same[session.slot] += session.group == group
        candidates = [
            i
            for i in range(count)
            if self._max_per_slot is None or total[i] < self._max_per_slot
        ]
        if not candidates:
            raise RuntimeError(
                f"every slot already holds {self._max_per_slot} sessions; "
                "close one or start the server with more GPUs"
            )
        # Ties go round-robin, so equal slots fill in turn.
        best = min(
            candidates,
            key=lambda i: (same[i], total[i], (i - self._next_slot) % count),
        )
        self._next_slot = (best + 1) % count
        return best

    def _reap(self) -> None:
        for session_id, session in list(self._sessions.items()):
            if not session.child.is_alive():
                session.child.stop()
                del self._sessions[session_id]

    def stop_all(self) -> None:
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        # Close every control socket first so the sessions wind down together.
        for session in sessions:
            with contextlib.suppress(OSError):
                session.child.ctrl.shutdown(socket.SHUT_RDWR)
        for session in sessions:
            session.child.stop()


def _stream_count(request: dict) -> int:
    streams = int(request.get("streams", 0))
    if not 0 <= streams <= 256:
        raise ValueError(f"a session takes 0 to 256 data streams, got {streams}")
    return streams


def _opened_reply(session_id: str, device: str) -> dict:
    return {
        "session": session_id,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "device": device,
        "heteropulse": __version__,
    }


def _session_main(
    handovers: server.Handovers,
    session_id: str,
    slot_label: str,
    handler: str,
    handler_kwargs: dict,
    open_request: dict,
    attach_timeout_s: float,
) -> None:
    received = handovers.receive()
    if received is None:
        return
    control, _ = received
    client = str(open_request.get("client"))
    try:
        module_name, _, attr = handler.partition(":")
        factory = getattr(importlib.import_module(module_name), attr)
        served = factory(open_request, **handler_kwargs)
    except Exception as exc:
        logger.exception(f"session {session_id}: building the handler failed")
        with contextlib.suppress(OSError):
            transport.send_message(control, transport.error_reply(exc))
        control.close()
        return
    transport.send_message(control, _opened_reply(session_id, slot_label))
    n_streams = int(open_request.get("streams", 0))
    streams = _attach_streams(handovers, n_streams, attach_timeout_s)
    if streams is None:
        logger.error(
            f"session {session_id}: the {n_streams} data streams from {client} "
            "did not all arrive"
        )
        served.close()
        control.close()
        return
    conn = transport.StripedConnection(control, client, streams)
    # The server stopping ends the session the way a client leaving does, so
    # the handler is closed either way rather than killed with the process.
    signal.signal(signal.SIGTERM, _exit_on_sigterm)
    threading.Thread(
        target=_end_when_parent_goes,
        args=(handovers, control),
        name="parent-watch",
        daemon=True,
    ).start()
    try:
        _serve_requests(conn, served)
    except (ConnectionError, OSError) as exc:
        logger.warning(f"session {session_id} lost its client {client}: {exc}")
    finally:
        try:
            served.close()
        finally:
            conn.close()


def _attach_streams(
    handovers: server.Handovers, count: int, timeout_s: float
) -> Optional[list[socket.socket]]:
    """Collect a session's data streams, in their client's order.

    Returns:
        The streams, or ``None`` if they did not all arrive in time.
    """
    streams: list[Optional[socket.socket]] = [None] * count
    deadline = time.monotonic() + timeout_s
    try:
        while None in streams:
            received = handovers.receive(max(0.0, deadline - time.monotonic()))
            if received is None:
                break
            stream, note = received
            index = note.get("index")
            if not isinstance(index, int) or not 0 <= index < count or streams[index]:
                # Not a stream this session is waiting for.
                stream.close()
                continue
            streams[index] = stream
            transport.send_message(stream, {"status": "attached"})
    except (socket.timeout, OSError):
        pass
    if None in streams:
        for stream in streams:
            if stream is not None:
                stream.close()
        return None
    return streams


def _end_when_parent_goes(handovers: server.Handovers, control: socket.socket) -> None:
    while True:
        try:
            received = handovers.receive()
        except OSError:
            break
        if received is None:
            break
        # A late or repeated attach: this session already has its streams.
        received[0].close()
    with contextlib.suppress(OSError):
        control.shutdown(socket.SHUT_RDWR)


def _exit_on_sigterm(_signum, _frame) -> None:
    raise SystemExit(0)


def _serve_requests(conn: transport.Connection, served: Handler) -> None:
    """Answer requests until the client closes."""
    while True:
        try:
            request = conn.recv()
        except transport.ConnectionClosed:
            return
        if isinstance(request, dict) and request.get("op") == "close":
            return
        started = time.perf_counter()
        try:
            if not isinstance(request, dict):
                raise TypeError(f"a request is a dict, got {type(request).__name__}")
            reply = served.handle(request)
            if not isinstance(reply, dict):
                raise TypeError(
                    f"the handler returned {type(reply).__name__}, expected a dict"
                )
            reply["server_s"] = time.perf_counter() - started
        except Exception as exc:
            reply = transport.error_reply(exc)
        try:
            conn.send(reply)
        except (TypeError, ValueError) as exc:
            # Encoding failed before anything was sent; report it instead.
            conn.send(transport.error_reply(exc))


def serve_resident(
    host: str,
    port: int,
    handler: Handler,
    app: App,
    *,
    token: Optional[str] = None,
    persist: bool = True,
    device: str = "",
    attach_timeout_s: float = 60.0,
    quickack: bool = False,
    on_ready: Optional[Callable[[int], None]] = None,
    stop: Optional[threading.Event] = None,
) -> None:
    """Serve ``handler`` from this thread, to one client at a time.

    Nothing is spawned: ``handler`` exists already, every request reaches it on
    the calling thread, and it keeps its state from one client to the next.
    A simulator that takes minutes to build is so built once and used by one
    training run after another. A client that opens a session while another
    is being served is refused at once, with a message naming that client.
    ``handler.close()`` runs once, as this function returns.

    Args:
        host: Address to bind.
        port: Port to bind; 0 picks a free one.
        handler: The object to serve.
        app: What clients must match to open a session.
        token: If set, only clients that present the same token are served.
        persist: Keep serving after a client leaves. ``False`` returns once
            the first session ends.
        device: How the open reply and the logs name the handler's device,
            such as ``"cuda:0"``.
        attach_timeout_s: How long a new session waits for its data streams.
        quickack: Acknowledge arriving requests at once; see
            :class:`~heteropulse.transport.Connection`.
        on_ready: Called with the bound port once the server listens.
        stop: Set it to make the server shut down, ending a live session.
    """
    listener = server.listen(host, port)
    done = threading.Event()
    desk = _Desk(app, token, device, attach_timeout_s)
    bound_port = listener.getsockname()[1]
    logger.info(
        f"resident {app.name} v{app.version} listening on {host}:{bound_port}"
        f"{f' on {device}' if device else ''}, {_auth_note(token)}, "
        f"heteropulse {__version__}"
    )
    if on_ready is not None:
        on_ready(bound_port)

    def on_connection(sock: socket.socket, peer: tuple) -> None:
        threading.Thread(
            target=desk.route, args=(sock, peer), name="route", daemon=True
        ).start()

    accepting = threading.Thread(
        target=server.accept_loop,
        args=(listener, on_connection, done),
        name="accept",
        daemon=True,
    )
    accepting.start()
    if stop is not None:
        threading.Thread(
            target=_relay_stop, args=(stop, done, desk), name="stop-watch", daemon=True
        ).start()
    try:
        while not done.is_set():
            live = desk.next_session(0.5)
            if live is None:
                continue
            try:
                _serve_live(live, handler, desk, quickack)
            finally:
                desk.end(live)
            if not persist:
                break
    finally:
        done.set()
        listener.close()
        accepting.join(5.0)
        handler.close()


def _relay_stop(stop: threading.Event, done: threading.Event, desk: _Desk) -> None:
    while not done.is_set():
        if stop.wait(0.5):
            desk.interrupt()
            done.set()


@dataclasses.dataclass
class _Live:
    """The session a resident server is serving or about to serve."""

    session_id: str
    client: str
    since: str
    control: socket.socket
    streams: list[Optional[socket.socket]]


class _Desk:
    """Front desk of a resident server: lets one client in at a time."""

    def __init__(
        self, app: App, token: Optional[str], device: str, attach_timeout_s: float
    ) -> None:
        self._app = app
        self._token = token
        self.device = device
        self._attach_timeout_s = attach_timeout_s
        self._cond = threading.Condition()
        self._live: Optional[_Live] = None
        self._interrupted = False
        self._opens: queue.Queue[_Live] = queue.Queue()

    def route(self, sock: socket.socket, peer: tuple) -> None:
        try:
            request = _read_first_frame(sock)
            op = request.get("op")
            if op == "open":
                _check_compatible(self._app, request)
                _check_token(self._token, request)
                self._admit(sock, request)
            elif op == "attach":
                _check_token(self._token, request)
                self._attach(sock, request)
            else:
                raise ValueError(f"expected an open or attach request, got {op!r}")
        except Exception as exc:
            _refuse(sock, peer, exc)

    def _admit(self, sock: socket.socket, request: dict) -> None:
        streams = _stream_count(request)
        with self._cond:
            if self._live is not None:
                raise RuntimeError(
                    f"this server is serving {self._live.client} since "
                    f"{self._live.since}; it serves one session at a time"
                )
            live = _Live(
                uuid.uuid4().hex[:12],
                str(request.get("client")),
                time.strftime("%Y-%m-%d %H:%M:%S"),
                sock,
                [None] * streams,
            )
            self._live = live
        self._opens.put(live)

    def _attach(self, sock: socket.socket, request: dict) -> None:
        with self._cond:
            live = self._live
            if live is None or str(request.get("session")) != live.session_id:
                raise KeyError(f"no open session {request.get('session')!r}")
            index = request.get("stream")
            if (
                not isinstance(index, int)
                or not 0 <= index < len(live.streams)
                or live.streams[index] is not None
            ):
                raise ValueError(
                    f"session {live.session_id} takes each of its "
                    f"{len(live.streams)} streams once, got stream {index!r}"
                )
            live.streams[index] = sock
            self._cond.notify_all()
        transport.send_message(sock, {"status": "attached"})

    def next_session(self, timeout_s: float) -> Optional[_Live]:
        """The next admitted session, or ``None`` after ``timeout_s``."""
        try:
            return self._opens.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def collect_streams(self, live: _Live) -> Optional[list[socket.socket]]:
        """Wait for a session's data streams; ``None`` if they do not all come."""
        deadline = time.monotonic() + self._attach_timeout_s
        with self._cond:
            while None in live.streams:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._interrupted:
                    return None
                self._cond.wait(remaining)
            return [stream for stream in live.streams if stream is not None]

    def end(self, live: _Live) -> None:
        with self._cond:
            if self._live is live:
                self._live = None

    def interrupt(self) -> None:
        """End the live session, if any, and refuse to wait for streams."""
        with self._cond:
            self._interrupted = True
            live = self._live
            self._cond.notify_all()
        if live is None:
            return
        for sock in [live.control, *live.streams]:
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)


def _serve_live(live: _Live, handler: Handler, desk: _Desk, quickack: bool) -> None:
    n_streams = len(live.streams)
    try:
        transport.send_message(
            live.control, _opened_reply(live.session_id, desk.device)
        )
    except OSError as exc:
        logger.warning(f"session {live.session_id}: {live.client} left: {exc}")
        live.control.close()
        return
    streams = desk.collect_streams(live)
    if streams is None:
        logger.error(
            f"session {live.session_id}: the {n_streams} data streams from "
            f"{live.client} did not all arrive"
        )
        for sock in [live.control, *live.streams]:
            if sock is not None:
                sock.close()
        return
    conn = transport.StripedConnection(
        live.control, live.client, streams, quickack=quickack
    )
    logger.info(
        f"session {live.session_id} for {live.client} ({n_streams} streams) opened"
    )
    served = _Counting(handler)
    try:
        _serve_requests(conn, served)
    except (ConnectionError, OSError) as exc:
        logger.warning(
            f"session {live.session_id} lost its client {live.client}: {exc}"
        )
    finally:
        conn.close()
        logger.info(
            f"session {live.session_id} for {live.client} ended after "
            f"{served.requests} requests"
        )


class _Counting:
    """Counts the requests a handler answers, for a session's closing log line."""

    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.requests = 0

    def handle(self, request: dict) -> dict:
        self.requests += 1
        return self.handler.handle(request)

    def close(self) -> None:
        self.handler.close()


def open_session(
    address: str,
    app: App,
    *,
    token: Optional[str] = None,
    streams: int = 0,
    group: str = "",
    require_same_code: bool = True,
    connect_timeout_s: float = 60.0,
    request_timeout_s: Optional[float] = None,
    quickack: bool = False,
) -> Session:
    """Open a session on the server at ``address``.

    Args:
        address: The server, as ``host:port``.
        app: What this client speaks; the server must serve the same.
        token: The server's token, if it was started with one.
        streams: Data connections that carry large frames in parallel.
        group: Sessions of one group are spread over the server's GPUs before
            sessions of different groups are, so sessions that run at the same
            time (a training split, say) do not pile onto one GPU.
        require_same_code: Refuse a server whose ``app.code`` differs.
        connect_timeout_s: How long to wait for each connection.
        request_timeout_s: How long any one call may take, or ``None``.
        quickack: Acknowledge replies at once; worth it for latency-bound
            calls made after pauses (see
            :class:`~heteropulse.transport.Connection`).

    Raises:
        RemoteError: If the server refused the session.
        ConnectionError: If the server cannot be reached.
    """
    auth = {} if token is None else {"token": str(token)}
    control = transport.connect(address, connect_timeout_s, request_timeout_s)
    stream_socks: list[socket.socket] = []
    try:
        opened = control.request(
            {
                "op": "open",
                "protocol": PROTOCOL,
                "heteropulse": __version__,
                "app": dataclasses.asdict(app),
                "require_same_code": bool(require_same_code),
                "streams": int(streams),
                "group": str(group),
                "client": f"{socket.gethostname()}:{os.getpid()}",
                **auth,
            }
        )
        for index in range(streams):
            stream = transport.connect(address, connect_timeout_s, request_timeout_s)
            stream_socks.append(stream.sock)
            stream.request(
                {"op": "attach", "session": opened["session"], "stream": index, **auth}
            )
    except BaseException:
        control.close()
        for sock in stream_socks:
            sock.close()
        raise
    conn = transport.StripedConnection(
        control.sock, address, stream_socks, quickack=quickack
    )
    return Session(conn, opened)


class Session:
    """The client end of a session.

    Not thread-safe: one call is in flight at a time.

    Attributes:
        server: What the server reported when the session opened: its
            ``session`` id, ``host``, ``pid`` and ``device``.
        round_trip_s: Wall time of the last call.
        server_s: The part of it the handler took.
    """

    def __init__(self, conn: transport.StripedConnection, server_info: dict) -> None:
        self._conn: Optional[transport.StripedConnection] = conn
        self.server = server_info
        self.round_trip_s = 0.0
        self.server_s = 0.0

    @property
    def bytes_sent(self) -> int:
        """Bytes this session has written."""
        return self._conn.bytes_sent if self._conn else 0

    @property
    def bytes_received(self) -> int:
        """Bytes this session has read."""
        return self._conn.bytes_received if self._conn else 0

    def call(self, op: str, **args: Any) -> dict:
        """Send the request ``{"op": op, **args}`` and return the reply.

        Raises:
            RemoteError: If the handler raised.
            ConnectionError: If the session is closed or its connection failed.
        """
        if self._conn is None:
            raise ConnectionError("this session is closed")
        started = time.perf_counter()
        reply = self._conn.request({"op": op, **args})
        self.round_trip_s = time.perf_counter() - started
        self.server_s = float(reply.pop("server_s", 0.0))
        return reply

    def close(self) -> None:
        """End the session, which ends its process. Idempotent."""
        if self._conn is None:
            return
        with contextlib.suppress(OSError):
            self._conn.send({"op": "close"})
        self._conn.close()
        self._conn = None
