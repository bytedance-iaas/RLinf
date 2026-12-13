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

"""Serve simulators and rendering from GPU hosts over plain TCP.

Training and policy inference stay on their accelerators; the parts of a
simulator that want an NVIDIA GPU run on another machine.

- :mod:`heteropulse.codec` and :mod:`heteropulse.transport`: the wire format
  and framed, optionally striped TCP connections.
- :mod:`heteropulse.session`: a remote object per client, served from a
  process of its own on one of the server's GPUs, or one resident object
  served to one client after another; both behind an optional shared token.
- :mod:`heteropulse.render`: MuJoCo rendering on a remote GPU while physics
  stays local, with a stand-in for robosuite's offscreen render context.

Submodules are imported on demand, so ``import heteropulse`` loads nothing
heavy.
"""

__version__ = "0.2.0"
