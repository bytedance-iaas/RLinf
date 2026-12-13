# HeteroPulse

English | [简体中文](README.zh-CN.md)

HeteroPulse runs the simulator of a reinforcement-learning job on GPU hosts
while training and policy inference stay on their own accelerators, and
connects the two over plain TCP.

Robot-learning jobs spend much of each step in simulation, and the
accelerators that train a policy are often not the ones that simulate or
render well. HeteroPulse leaves the training and inference side as it is and
serves the simulator, or only its rendering, from NVIDIA hosts. It does not
depend on a training framework: a job calls a session the way it would call
its simulator.

- **Sessions.** A simulator, or any object behind a request handler, runs on a
  GPU host in a process of its own, one per client, placed on the least busy
  GPU. Large observations cross over several TCP streams at once.
- **Resident sessions.** An object that already exists, such as a simulator
  that took minutes to build, is served from its own process to one client
  after another and keeps its state between them.
- **Remote rendering.** Physics stays next to the policy and only MuJoCo's
  drawing moves to a GPU host; a frame is bit for bit the one that GPU would
  draw locally. A robosuite simulator renders remotely after one function
  call.

Version 0.1.0 served ManiSkill sessions from an RTX 4090 and LIBERO rendering
from an L20 to Ascend NPU training hosts. Version 0.2.0 adds resident sessions
and a shared token; the Isaac Lab 3.0 environment server and rsl_rl client
that use them live in the `remote_env` directory of the
[IsaacLab](https://github.com/bytedance-iaas/IsaacLab) repository. Planned
work is in [TODO.md](TODO.md).

## Install

```bash
pip install heteropulse            # clients and the session server
pip install "heteropulse[render]"  # a render server: adds MuJoCo and PyOpenGL
```

Python 3.10 or newer. The only required dependency is numpy; torch tensors are
sent when torch is installed. Servers run on Linux. A render server needs an
NVIDIA driver with EGL and must run the MuJoCo version its clients run, so pin
it, for example `pip install "heteropulse[render]" mujoco==3.3.7`.

## Sessions

A session is a remote object with a process of its own. The server side is a
handler class:

```python
# my_sim/served.py
class SimHandler:
    def __init__(self, open_request):
        self.sim = None

    def handle(self, request):           # one request in, one reply out
        if request["op"] == "make":
            self.sim = build_sim(**request["args"])
            return {"num_envs": self.sim.num_envs}
        if request["op"] == "step":
            obs, reward = self.sim.step(request["actions"])
            return {"obs": obs, "reward": reward}
        raise ValueError(f"unknown op {request['op']!r}")

    def close(self):                     # runs when the client leaves
        if self.sim is not None:
            self.sim.close()
```

```python
from heteropulse import devices, session

APP = session.App("my-sim", version=1)

# GPU host
session.serve("0.0.0.0", 18991, devices.gpu_slots([0, 1]),
              "my_sim.served:SimHandler", APP)

# training host
sim = session.open_session("gpu-host:18991", APP, streams=16, group="train")
sim.call("make", args={...})
reply = sim.call("step", actions=actions)
print(sim.round_trip_s, sim.server_s)   # the last call's wall and handler time
sim.close()
```

- A request is a dict with an `"op"`; values may be `None`, bools, numbers,
  strings, bytes, lists, tuples, dicts with string keys, numpy arrays and CPU
  torch tensors (bfloat16 included). Nothing is pickled.
- An exception in the handler comes back as `heteropulse.transport.RemoteError`
  with the remote traceback, and the session keeps serving.
- A new session goes to the GPU with the fewest live sessions of its `group`,
  then the fewest overall, so one group's sessions spread over the GPUs
  before two share one. `max_sessions_per_slot` caps a GPU.
- Several sessions can share one GPU at full speed under NVIDIA MPS: start
  `nvidia-cuda-mps-control -d` on the GPU host before the server.

### Resident sessions

`serve_resident` serves one handler that already exists, from the calling
thread, to one client at a time. Nothing is spawned, and the handler keeps its
state from one client to the next, so a simulator that takes minutes to build
is built once and used by one training run after another:

```python
# GPU host: the simulator is built once, before serving
class EnvHandler:
    def __init__(self, env):
        self.env = env

    def handle(self, request):
        if request["op"] == "step":
            obs, reward = self.env.step(request["actions"])
            return {"obs": obs, "reward": reward}
        raise ValueError(f"unknown op {request['op']!r}")

    def close(self):                     # runs once, when serve_resident returns
        self.env.close()

session.serve_resident("0.0.0.0", 18991, EnvHandler(env), APP,
                       token=os.environ["TOKEN"], device="cuda:0")

# training host: the same client as for any session
sim = session.open_session("gpu-host:18991", APP, token=os.environ["TOKEN"])
```

- Every request reaches the handler on the thread that called
  `serve_resident`, which suits simulators that must be driven from the main
  thread.
- A client that opens a session while another is being served is refused at
  once, with a message naming that client. A client that exits frees the
  server at once; one that vanishes (host powered off, network partition)
  frees it within about three minutes.
- `persist=False` returns once the first client leaves; the default keeps
  serving until `stop` is set or the process is interrupted.

### Tokens

A server started with a `token` opens sessions only for clients that pass the
same `token` to `open_session`; every data stream is checked too, and a
mismatch is refused with a message that repeats neither token. The token
crosses the network as it is: it keeps strangers off a server, but is no
secret from someone who can read the traffic, so the network advice below
still applies. A server without a token serves every client that reaches it.

## Remote rendering

On the GPU host:

```bash
heteropulse-render --port 18990 --gpus 0 --procs-per-gpu 2
```

The server needs no simulator, robot or asset files. A model arrives as a
compiled MJB file the first time a client asks for its *visual signature* (a
hash of everything a render context is built from), and is cached for every
worker; models built from the same assets share one context.

In each simulator process, before the simulator builds its envs:

```python
from heteropulse.render.robosuite import install_remote_render, session_times

install_remote_render("gpu-host:18990")
env = OffScreenRenderEnv(...)   # renders on gpu-host from here on
round_trip_s, server_s, draw_s = session_times()
```

`install_remote_render` replaces robosuite's offscreen render context in the
calling process. For other MuJoCo code, use
`heteropulse.render.client.RenderSession` and `heteropulse.render.scene`
directly. Models with skins or flexible bodies, and textures changed at
runtime, are refused rather than drawn wrong.

## Compatibility and safety

- Both ends must speak the same frame version and session or render protocol;
  the handshake refuses a mismatch and names both versions. A session server
  also refuses a client of another `App` name, version or `code`
  fingerprint (opt out with `require_same_code=False`).
- Servers bind to 0.0.0.0 by default. Start them with a `token` to refuse
  clients that do not know it; there is no TLS, so also keep them on a network
  only your training hosts can reach, or close the port to others with a
  firewall or security group. Before a handshake completes, a peer can make a
  server read at most 1 MiB.
- Every connection sets TCP keepalive and a user timeout, so a client that
  vanishes (host powered off, network partition) is dropped within about
  three minutes and its GPU freed.
- A failure that may leave a frame half read (a timeout, a reset) closes the
  connection; later calls raise `ConnectionError` instead of reading a stale
  reply. A render session reconnects once per call and registers its models
  again, so a restarted render server does not stop training.

## Development

```bash
pip install -e ".[test]" ruff
pytest                       # MuJoCo tests skip without mujoco and a GL backend
MUJOCO_GL=egl pytest         # on a GPU host, with the render extra installed
ruff check src tests && ruff format --check src tests
```

### Manual check of a render server

1. On a GPU host: `pip install "heteropulse[render]" mujoco==<client version>`,
   then `heteropulse-render --port 18990 --gpus 0`. The log names each worker's
   GPU and renderer, for example `worker 0 renders on GPU 0 (EGL device 0) with
   NVIDIA GeForce RTX 4090/PCIe/SSE2`.
2. On a client with the same MuJoCo, render a frame and compare it with a local
   one:

   ```python
   import mujoco, numpy as np
   from heteropulse.render.client import RenderSession
   from heteropulse.render.scene import frame_constants

   model = mujoco.MjModel.from_xml_string(XML)   # any model with a camera
   data = mujoco.MjData(model); mujoco.mj_forward(model, data)
   scene = mujoco.MjvScene(model, maxgeom=1000)
   camera = mujoco.MjvCamera(); camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
   mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), mujoco.MjvPerturb(),
                          camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
   session = RenderSession("gpu-host:18990")
   rgb, _ = session.render(session.register(model), session.pack_scene(scene),
                           frame_constants(model), (256, 256), (256, 256), False)
   print(rgb.shape, rgb.mean(), session.server)
   ```

   `tests/test_render.py` does the same against a local server and compares
   the frames bit for bit.

## License

Apache License 2.0.
