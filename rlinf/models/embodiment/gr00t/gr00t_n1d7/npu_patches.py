# Copyright 2026 The RLinf Authors.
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

"""Ascend NPU patches for building GR00T N1.7.

N1.7's backbone is Qwen3-VL, which Transformers implements itself, so unlike
N1.6 there is no vendored attention to repair. The backbone runs with SDPA on
every platform (see :func:`get_model`), so only the fused kernels, the DiT's
SDPA mask, and the optional torchcodec import need Ascend handling.
"""

from __future__ import annotations

from rlinf.models.embodiment.gr00t.npu_common import (
    hide_unimportable_torchcodec,
    is_npu,
)

# Patcher references replacement objects by string path.
_COMMON = "rlinf.models.embodiment.gr00t.npu_common"


def apply_npu_patches(patcher) -> dict | None:
    """Register the Ascend patches for building GR00T N1.7; return restore state.

    No-op returning ``None`` off NPU. Call before ``patcher.apply()``; pass the
    result to :func:`restore_npu_patches` after model construction. Installs:

    * fused NPU kernels for Qwen3-VL text RMSNorm / rotary embedding (kept for
      the model's lifetime, not restored);
    * a DiT SDPA context that gives the Ascend kernel a mask shape it accepts;
    * a meta-path finder that turns a CUDA-only torchcodec ``OSError`` into
      ``ImportError``, matching GR00T's optional-import handlers.
    """
    if not is_npu():
        return None

    hide_unimportable_torchcodec()

    patcher.add_patch(
        "transformers.models.qwen3_vl.modeling_qwen3_vl.apply_rotary_pos_emb",
        f"{_COMMON}.npu_apply_rotary_pos_emb",
    )
    patcher.add_patch(
        "transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLTextRMSNorm.forward",
        f"{_COMMON}.npu_rmsnorm_forward",
    )
    patcher.add_patch(
        "gr00t.model.modules.dit._sdpa_context",
        f"{_COMMON}.npu_sdpa_context",
    )

    return {}


def restore_npu_patches(patcher, state: dict | None) -> None:
    """Undo the process-global patches from :func:`apply_npu_patches`.

    ``state`` is that call's return value. N1.7 installs nothing that has to be
    undone: the fused RMSNorm / rotary patches stay for the model's lifetime.
    """
