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

"""What a MuJoCo frame needs on the far side of a remote renderer.

``mjr_render`` reads two things only: the abstract scene (``mjvScene``) and the
GPU resources of an ``mjrContext``. The client therefore runs
``mjv_updateScene`` next to the physics and sends the scene, and the server
keeps one context per *visual signature*: a hash of everything
``mjr_makeContext`` reads, which is the meshes, textures, materials, height
fields, plane geoms and visual options. Body poses are not part of it, so every
rebuild of a scene, and every task drawn from the same assets, shares one
context.

The context also bakes in the model extent, which changes with poses. It scales
the shadow and fog distances, which travel with every frame instead
(:func:`frame_constants`), and the tessellation of infinite planes, which puts
the extent into the signature of the models that have one.

MuJoCo is imported inside the functions: a render server process must set its
EGL device before the first ``import mujoco``.
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional, Sequence

import numpy as np

# Model arrays mjr_makeContext reads, by name prefix. Everything else a frame
# needs (poses, colours, sizes, cameras, lights) is resolved into the scene.
_VISUAL_ARRAY_PREFIXES = ("mesh_", "tex_", "mat_", "hfield_", "skin_")
_VISUAL_OPTION_GROUPS = ("global_", "quality", "headlight", "map", "scale", "rgba")
# Scene-level fields mjr_render reads besides geoms, lights and cameras.
_SCENE_FIELDS = (
    "enabletransform",
    "translate",
    "rotate",
    "scale",
    "stereo",
    "flags",
    "framewidth",
    "framergb",
)


def check_renderable(model) -> None:
    """Reject models whose frames carry data the scene packing does not send.

    Raises:
        NotImplementedError: For models with skins or flexible bodies.
    """
    for count in ("nskin", "nflex"):
        if getattr(model, count, 0):
            raise NotImplementedError(
                f"remote rendering does not support models with {count}="
                f"{getattr(model, count)}; render this simulator locally"
            )


def visual_signature(model) -> str:
    """Hash everything a render context is built from.

    Two models with the same signature can share one ``mjrContext``.
    """
    import mujoco

    digest = hashlib.sha256(mujoco.__version__.encode())
    for name in sorted(dir(model)):
        if name.startswith(_VISUAL_ARRAY_PREFIXES):
            value = getattr(model, name)
            if isinstance(value, np.ndarray):
                _hash_array(digest, name, value)
    for group in _VISUAL_OPTION_GROUPS:
        options = getattr(model.vis, group)
        for field in _property_names(type(options)):
            _hash_array(
                digest, f"vis.{group}.{field}", np.asarray(getattr(options, field))
            )
    # Plane geoms are the only geoms a context holds geometry for.
    planes = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    _hash_array(digest, "plane_size", model.geom_size[planes])
    _hash_array(digest, "plane_matid", model.geom_matid[planes])
    if (model.geom_size[planes][:, :2] <= 0).any():
        # An infinite plane is tessellated out to zfar, which scales with the extent.
        _hash_array(digest, "stat.extent", np.asarray(model.stat.extent))
    return digest.hexdigest()[:32]


def _hash_array(digest, name: str, value: np.ndarray) -> None:
    digest.update(f"{name}:{value.dtype.str}:{value.shape};".encode())
    digest.update(np.ascontiguousarray(value).data)


def model_bytes(model) -> np.ndarray:
    """Serialize a compiled model to MJB, as a ``uint8`` array."""
    import mujoco

    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buffer)
    return buffer


def frame_constants(model) -> dict[str, float]:
    """Model values a frame needs that its visual signature leaves out."""
    return {"extent": float(model.stat.extent)}


def apply_frame_constants(con, model, constants: dict[str, float]) -> None:
    """Set the context values ``mjr_makeContext`` derives from the extent.

    ``model`` is the one ``con`` was built from; it only supplies the visual
    options, which the signature guarantees match the client's.
    """
    extent = float(constants["extent"])
    vis_map = model.vis.map
    con.shadowClip = extent * vis_map.shadowclip
    con.fogStart = extent * vis_map.fogstart
    con.fogEnd = extent * vis_map.fogend


def _property_names(cls: type) -> list[str]:
    return sorted(
        name
        for name, attr in vars(cls).items()
        if isinstance(attr, property) and not name.startswith("_")
    )


class _StructColumns:
    """Copies one MuJoCo struct type, field by field, into numpy columns.

    The fields are read off the installed bindings, so the copy follows the
    MuJoCo version; both ends must run the same one.
    """

    def __init__(self, sample: Any, names: Optional[Sequence[str]] = None) -> None:
        self.fields: list[tuple[str, str, Any]] = []
        for name in names or _property_names(type(sample)):
            value = getattr(sample, name)
            if isinstance(value, np.ndarray):
                self.fields.append((name, "array", (value.shape, value.dtype)))
            elif isinstance(value, str):
                self.fields.append((name, "str", None))
            elif isinstance(value, (bool, int, float)):
                self.fields.append((name, "scalar", np.asarray(value).dtype))
            elif hasattr(value, "__int__"):
                # A bound C enum: sent as its integer, rebuilt as the enum type.
                self.fields.append((name, "enum", type(value)))
            else:
                raise TypeError(
                    f"{type(sample).__name__}.{name} has unsupported type "
                    f"{type(value).__name__}"
                )

    def pack(self, items: Sequence[Any], count: int) -> dict[str, Any]:
        columns: dict[str, Any] = {}
        for name, kind, meta in self.fields:
            if kind == "array":
                shape, dtype = meta
                columns[name] = np.empty((count, *shape), dtype=dtype)
            elif kind == "str":
                columns[name] = [""] * count
            elif kind == "enum":
                columns[name] = np.empty(count, dtype=np.int64)
            else:
                columns[name] = np.empty(count, dtype=meta)
        for i in range(count):
            item = items[i]
            for name, kind, _ in self.fields:
                value = getattr(item, name)
                columns[name][i] = int(value) if kind == "enum" else value
        return columns

    def unpack(self, columns: dict[str, Any], items: Sequence[Any], count: int) -> None:
        expected = {name for name, _, _ in self.fields}
        if set(columns) != expected:
            raise ValueError(
                "scene fields differ between the two ends, which means they run "
                f"different MuJoCo versions: missing {sorted(expected - set(columns))}, "
                f"unexpected {sorted(set(columns) - expected)}"
            )
        for i in range(count):
            item = items[i]
            for name, kind, meta in self.fields:
                value = columns[name][i]
                if kind == "array":
                    getattr(item, name)[...] = value
                elif kind == "str":
                    setattr(item, name, value)
                elif kind == "enum":
                    setattr(item, name, meta(int(value)))
                else:
                    setattr(item, name, value.item())


class SceneCodec:
    """Packs the parts of an ``mjvScene`` that ``mjr_render`` reads.

    The instance holds no scene; one codec packs or unpacks any scene of the
    installed MuJoCo.
    """

    def __init__(self) -> None:
        import mujoco

        # Field kinds come from default-constructed structs: a scene's own
        # buffers hold uninitialized memory until mjv_updateScene fills them.
        self._geom = _StructColumns(mujoco.MjvGeom())
        self._light = _StructColumns(mujoco.MjvLight())
        self._camera = _StructColumns(mujoco.MjvGLCamera())
        self._scene = _StructColumns(mujoco.MjvScene(), names=_SCENE_FIELDS)

    def pack(self, scene) -> dict[str, Any]:
        """Copy what ``mjr_render`` will read out of ``scene``."""
        if scene.nskin or getattr(scene, "nflex", 0):
            raise NotImplementedError(
                "remote rendering does not send skin or flex vertices"
            )
        return {
            "ngeom": int(scene.ngeom),
            "geoms": self._geom.pack(scene.geoms, scene.ngeom),
            "nlight": int(scene.nlight),
            "lights": self._light.pack(scene.lights, scene.nlight),
            "camera": self._camera.pack(scene.camera, len(scene.camera)),
            "scene": self._scene.pack([scene], 1),
        }

    def unpack(self, payload: dict[str, Any], scene) -> None:
        """Write a :meth:`pack` result into ``scene``."""
        ngeom = int(payload["ngeom"])
        if ngeom > scene.maxgeom:
            raise ValueError(
                f"frame has {ngeom} geoms, the render buffer holds {scene.maxgeom}"
            )
        self._geom.unpack(payload["geoms"], scene.geoms, ngeom)
        scene.ngeom = ngeom
        nlight = int(payload["nlight"])
        self._light.unpack(payload["lights"], scene.lights, nlight)
        scene.nlight = nlight
        self._camera.unpack(payload["camera"], scene.camera, len(scene.camera))
        self._scene.unpack(payload["scene"], [scene], 1)
