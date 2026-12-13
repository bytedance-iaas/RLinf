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

"""The wire format: one JSON header and a list of binary buffers.

The header carries the object tree; arrays, tensors and byte strings are
replaced by references to buffers, so bulk data is never parsed or turned into
text. Decoding builds only the types :func:`encode` accepts and never
unpickles, so a peer can make this process allocate memory but cannot make it
run code.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

# Marks a JSON object as an encoded value rather than a dict. A dict that uses
# it as a key is rejected, so the two can never be confused.
_TAG = "\x00"

# numpy dtype kinds whose bytes round-trip exactly: bool, int, uint, float,
# complex. Object, string and datetime arrays are refused.
_ARRAY_KINDS = frozenset("biufc")


def encode(obj: Any) -> tuple[bytes, list[memoryview]]:
    """Split ``obj`` into a JSON header and the buffers it references.

    Accepts ``None``, ``bool``, ``int``, ``float``, ``str``, ``bytes``,
    ``bytearray``, ``list``, ``tuple``, ``dict`` with ``str`` keys, numpy arrays
    and scalars of a numeric or bool dtype, and CPU ``torch.Tensor`` of any
    dtype including ``bfloat16``. Tuples and numpy scalars keep their type. Any
    other type raises ``TypeError`` naming where in ``obj`` it was found.

    Args:
        obj: The value to send.

    Returns:
        The UTF-8 JSON header and the buffers, in reference order. The buffers
        share memory with ``obj`` where its layout allows.
    """
    buffers: list[memoryview] = []
    tree = _encode(obj, buffers, "obj")
    return json.dumps(tree, separators=(",", ":")).encode(), buffers


def decode(header: bytes, buffers: list) -> Any:
    """Rebuild the value :func:`encode` split into ``header`` and ``buffers``.

    Arrays and tensors are views of ``buffers`` and are writable when the
    buffers are. Byte strings come back as ``bytes``.

    Raises:
        ValueError: If the header is not one :func:`encode` produced.
    """
    try:
        return _decode(json.loads(header), buffers)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"malformed message header: {exc!r}") from exc


def _encode(obj: Any, buffers: list[memoryview], path: str) -> Any:
    # numpy.float64 subclasses float, so numeric numpy scalars are matched first
    # to keep their dtype. numpy.str_ and numpy.bytes_ fall through to str/bytes.
    if isinstance(obj, np.generic) and obj.dtype.kind in _ARRAY_KINDS:
        return {_TAG: "npscalar", **_add_array(np.asarray(obj), buffers, path)}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.ndarray):
        return {_TAG: "ndarray", **_add_array(obj, buffers, path)}
    if isinstance(obj, (bytes, bytearray)):
        buffers.append(memoryview(obj))
        return {_TAG: "bytes", "i": len(buffers) - 1}
    if isinstance(obj, (list, tuple)):
        items = [_encode(v, buffers, f"{path}[{i}]") for i, v in enumerate(obj)]
        return {_TAG: "tuple", "v": items} if isinstance(obj, tuple) else items
    if isinstance(obj, dict):
        encoded = {}
        for key, value in obj.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{path}: dict keys must be str, found {type(key).__name__} {key!r}"
                )
            if key == _TAG:
                raise TypeError(f"{path}: the dict key {key!r} is reserved")
            encoded[key] = _encode(value, buffers, f"{path}[{key!r}]")
        return encoded
    if type(obj).__module__.startswith("torch"):
        import torch

        if isinstance(obj, torch.Tensor):
            return _encode_tensor(obj, buffers, path)
    raise TypeError(
        f"{path}: cannot send {type(obj).__module__}.{type(obj).__qualname__}"
    )


def _add_array(array: np.ndarray, buffers: list[memoryview], path: str) -> dict:
    if array.dtype.kind not in _ARRAY_KINDS:
        raise TypeError(f"{path}: cannot send a numpy array of dtype {array.dtype}")
    flat = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    buffers.append(memoryview(flat))
    return {"i": len(buffers) - 1, "d": array.dtype.str, "s": list(array.shape)}


def _encode_tensor(tensor, buffers: list[memoryview], path: str) -> dict:
    import torch

    if tensor.device.type != "cpu":
        raise TypeError(
            f"{path}: move the tensor to the CPU first, found {tensor.device}"
        )
    # A byte view carries every dtype, bfloat16 included, which numpy lacks.
    flat = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    buffers.append(memoryview(flat.numpy()))
    return {
        _TAG: "tensor",
        "i": len(buffers) - 1,
        "d": str(tensor.dtype).replace("torch.", "", 1),
        "s": list(tensor.shape),
    }


def _decode(node: Any, buffers: list) -> Any:
    if isinstance(node, list):
        return [_decode(v, buffers) for v in node]
    if not isinstance(node, dict):
        return node
    tag = node.get(_TAG)
    if tag is None:
        return {k: _decode(v, buffers) for k, v in node.items()}
    if tag == "tuple":
        return tuple(_decode(v, buffers) for v in node["v"])
    if tag == "bytes":
        return bytes(buffers[node["i"]])
    if tag == "ndarray":
        return _decode_array(node, buffers)
    if tag == "npscalar":
        return _decode_array(node, buffers)[()]
    if tag == "tensor":
        return _decode_tensor(node, buffers)
    raise ValueError(f"unknown value tag {tag!r}")


def _decode_array(node: dict, buffers: list) -> np.ndarray:
    dtype = np.dtype(node["d"])
    if dtype.kind not in _ARRAY_KINDS:
        raise ValueError(f"refusing to decode an array of dtype {dtype}")
    return np.frombuffer(buffers[node["i"]], dtype=dtype).reshape(node["s"])


def _decode_tensor(node: dict, buffers: list):
    import torch

    dtype = getattr(torch, node["d"], None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown tensor dtype {node['d']!r}")
    buffer = buffers[node["i"]]
    if len(buffer) == 0:
        # torch.frombuffer refuses an empty buffer.
        return torch.empty(node["s"], dtype=dtype)
    return torch.frombuffer(buffer, dtype=dtype).reshape(node["s"])
