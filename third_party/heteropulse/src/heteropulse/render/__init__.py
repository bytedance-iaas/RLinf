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

"""MuJoCo rendering on a remote GPU while physics stays local.

- :mod:`.scene`: what a frame needs on the far side, and the visual signature
  that lets models built from the same assets share one render context.
- :mod:`.server`: the render server, ``heteropulse-render``.
- :mod:`.client`: :class:`~.client.RenderSession`, a process's connection to it.
- :mod:`.robosuite`: a stand-in for robosuite's offscreen render context, so a
  robosuite simulator renders remotely without changes.

Both ends must run the same MuJoCo version, which the handshake checks.
"""

#: Version of the request vocabulary between render clients and servers.
PROTOCOL = 1

#: Port the render server listens on by default.
DEFAULT_PORT = 18990
