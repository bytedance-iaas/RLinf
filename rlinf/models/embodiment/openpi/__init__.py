# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from typing import Any

from rlinf.config import torch_dtype_from_precision
from rlinf.models.embodiment.openpi.checkpoint import (
    FULL_WEIGHTS_CANDIDATES,
    load_base_safetensors,
    load_full_weights,
    resolve_full_weights,
    resolve_model_safetensors,
)
from rlinf.models.embodiment.openpi.modules.utils import (
    inductor_available,
    set_npu_fused_attention,
    set_npu_fused_rms_norm,
    set_npu_fused_rope,
    set_torch_compile,
)
from rlinf.models.embodiment.openpi.rlt_config import build_rlt_config
from rlinf.utils.logging import get_logger

logger = get_logger()


def resolve_torch_compile(model_cfg: Any) -> bool:
    """Whether to compile OpenPI's fused RoPE/GELU kernels.

    The kernels go through Triton, which has no NPU backend: on Ascend the
    compile fails with "0 active drivers" and takes the rollout worker down,
    leaving the actor waiting on a weight broadcast until HCCL times out. They
    are therefore never compiled on an NPU, and a config that asks for it there
    gets a warning. Every other platform follows ``openpi.torch_compile``
    where Triton can be imported.

    Args:
        model_cfg (Any): The ``openpi`` config node of the model.

    Returns:
        bool: True to compile the fused kernels.
    """
    from omegaconf import OmegaConf

    from rlinf.scheduler import Worker

    configured = bool(OmegaConf.select(model_cfg, "torch_compile", default=True))
    if Worker.torch_device_type == "npu":
        if configured:
            logger.warning(
                "openpi.torch_compile is set, but Triton has no NPU backend; "
                "running the fused RoPE/GELU kernels without compiling them."
            )
        return False
    return configured and inductor_available()


def _resolve_npu_kernel(model_cfg: Any, field: str, kernel: str) -> bool:
    """Read one ``openpi`` fused-kernel switch, which only applies on Ascend.

    A config that asks for a CANN kernel on another platform gets a warning and
    the portable path rather than a failure at the first forward. Every switch
    defaults to off, so a workload opts in after comparing the two.

    Args:
        model_cfg (Any): The ``openpi`` config node of the model.
        field (str): The config field holding the switch.
        kernel (str): The ``torch_npu`` function the switch selects, for the
            warning text.

    Returns:
        bool: True to use the fused kernel.
    """
    from omegaconf import OmegaConf

    from rlinf.scheduler import Worker

    configured = bool(OmegaConf.select(model_cfg, field, default=False))
    if configured and Worker.torch_device_type != "npu":
        logger.warning(
            "openpi.%s is set, but %s needs an Ascend NPU; using the portable "
            "path instead.",
            field,
            kernel,
        )
        return False
    return configured


def resolve_npu_fused_attention(model_cfg: Any) -> bool:
    """Whether Gemma attention runs through CANN's FlashAttentionScore.

    Args:
        model_cfg (Any): The ``openpi`` config node of the model.

    Returns:
        bool: True to route attention through ``npu_fusion_attention``.
    """
    return _resolve_npu_kernel(model_cfg, "npu_fused_attention", "npu_fusion_attention")


def resolve_npu_fused_rms_norm(model_cfg: Any) -> bool:
    """Whether non-adaptive Gemma RMSNorm runs through ``npu_rms_norm``.

    Args:
        model_cfg (Any): The ``openpi`` config node of the model.

    Returns:
        bool: True to route non-adaptive RMSNorm through the fused kernel.
    """
    return _resolve_npu_kernel(model_cfg, "npu_fused_rms_norm", "npu_rms_norm")


def resolve_npu_fused_rope(model_cfg: Any) -> bool:
    """Whether the Gemma RoPE rotation runs through ``npu_rotary_mul``.

    Args:
        model_cfg (Any): The ``openpi`` config node of the model.

    Returns:
        bool: True to route the RoPE rotation through the fused kernel.
    """
    return _resolve_npu_kernel(model_cfg, "npu_fused_rope", "npu_rotary_mul")


def get_model(cfg: Any, torch_dtype: Any = None) -> Any:
    """Build an OpenPI PyTorch Pi0/Pi0.5 model from ``actor.model`` config.

    ``cfg.model_path`` may point at either a new-format base checkpoint
    containing ``model.safetensors`` or ``model.safetensors.index.json``, or an
    RLinf FSDP SFT checkpoint containing ``full_weights.pt``. Model shape comes
    from YAML; no checkpoint ``config.json`` is read.
    ``cfg.openpi.task`` selects ``Pi0`` (SFT) or a
    task subclass; omitted ``task`` defaults to SFT.

    ``cfg.precision`` controls parameter storage. ``cfg.openpi.embed_dtype``
    controls backbone activations and defaults to the parameter precision.
    """
    import pathlib

    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi.pi0 import Pi0
    from rlinf.models.embodiment.openpi.pi0_config import Pi0Config

    model_cfg = cfg.openpi
    set_torch_compile(resolve_torch_compile(model_cfg))
    set_npu_fused_attention(resolve_npu_fused_attention(model_cfg))
    set_npu_fused_rms_norm(resolve_npu_fused_rms_norm(model_cfg))
    set_npu_fused_rope(resolve_npu_fused_rope(model_cfg))
    # Existing Pi0.5 templates predate the explicit switch, so preserve their
    # behavior by default. Pi0 templates set this field to False explicitly.
    pi05 = bool(OmegaConf.select(cfg, "pi05", default=True))
    target_dtype = (
        torch_dtype
        if torch_dtype is not None
        else torch_dtype_from_precision(cfg.precision)
    )
    embed_precision = OmegaConf.select(model_cfg, "embed_dtype", default=None)
    embed_dtype = (
        target_dtype
        if embed_precision is None
        else torch_dtype_from_precision(embed_precision)
    )

    model_path = pathlib.Path(cfg.model_path).expanduser()
    safetensors_path = resolve_model_safetensors(model_path)
    full_weights_path = resolve_full_weights(model_path)
    if safetensors_path is None and full_weights_path is None:
        raise FileNotFoundError(
            "openpi checkpoint not found. Expected either "
            f"{model_path}/model.safetensors, "
            f"{model_path}/model.safetensors.index.json, or one of "
            f"{[str(model_path / rel) for rel in FULL_WEIGHTS_CANDIDATES]}."
        )
    if full_weights_path is not None and safetensors_path is not None:
        logger.warning(
            "openpi: both %s and %s exist; loading full_weights (RLinf "
            "resume) and ignoring the safetensors checkpoint. Remove the "
            "leftover file if that is not what you intended.",
            full_weights_path,
            safetensors_path,
        )

    action_horizon, action_chunk = _resolve_action_horizon_and_chunk(cfg, model_cfg)
    action_env_dim = int(
        OmegaConf.select(model_cfg, "action_env_dim", default=cfg.action_dim)
    )
    num_steps = OmegaConf.select(model_cfg, "num_steps", default=None)
    num_steps = int(num_steps) if num_steps is not None else int(cfg.num_steps)

    pi0_kwargs = {
        "pi05": pi05,
        "action_horizon": action_horizon,
        "action_dim": int(model_cfg.model_action_dim),
        "paligemma_variant": str(model_cfg.paligemma_variant),
        "action_expert_variant": str(model_cfg.action_expert_variant),
        "dtype": _pi0_dtype_name(embed_dtype),
        "pcd": False,
        "pytorch_numerics": bool(
            OmegaConf.select(model_cfg, "pytorch_numerics", default=False)
        ),
        "skip_masked_images": bool(
            OmegaConf.select(model_cfg, "skip_masked_images", default=False)
        ),
    }
    discrete_state_input = OmegaConf.select(
        model_cfg, "discrete_state_input", default=None
    )
    if discrete_state_input is not None:
        pi0_kwargs["discrete_state_input"] = bool(discrete_state_input)
    max_token_len = OmegaConf.select(model_cfg, "max_token_len", default=None)
    if max_token_len is not None:
        pi0_kwargs["max_token_len"] = int(max_token_len)
    pi0_kwargs["short_memory"] = bool(
        OmegaConf.select(model_cfg, "short_memory", default=False)
    )
    if pi0_kwargs["short_memory"]:
        temporal_layers = model_cfg.get("short_memory_temporal_layers")
        if temporal_layers is not None:
            pi0_kwargs["short_memory_temporal_layers"] = tuple(temporal_layers)
        drop_history_layer = model_cfg.get("short_memory_drop_history_layer")
        if drop_history_layer is not None:
            pi0_kwargs["short_memory_drop_history_layer"] = int(drop_history_layer)

    pi0_config = Pi0Config(**pi0_kwargs)
    rlt_cfg = build_rlt_config(model_cfg, parent_cfg=cfg)
    runtime = {
        "num_steps": num_steps,
        "action_env_dim": action_env_dim,
        "action_chunk": action_chunk,
    }

    task = OmegaConf.select(model_cfg, "task", default="sft")
    task = str(task).lower() if task is not None else "sft"
    if pi0_config.short_memory and task not in ("eval", "sft"):
        raise ValueError(
            f"openpi.short_memory supports task='eval' or 'sft'; got {task!r}. "
            "RL replay does not carry camera history."
        )

    if task == "sft":
        model = Pi0(
            pi0_config,
            num_steps=num_steps,
            action_env_dim=action_env_dim,
            action_chunk=action_chunk,
            rlt_cfg=rlt_cfg,
        )
    elif task == "eval":
        from rlinf.models.embodiment.openpi.tasks.eval import Pi0Eval

        config_name = _require_config_name(model_cfg, task)
        model = Pi0Eval(
            pi0_config,
            **runtime,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
            rlt_cfg=rlt_cfg,
            eval_batch_size=OmegaConf.select(
                model_cfg, "eval_batch_size", default=None
            ),
            eval_seed=OmegaConf.select(model_cfg, "eval_seed", default=None),
            sample_compile=bool(
                OmegaConf.select(model_cfg, "sample_compile", default=False)
            ),
            rtc_enabled=bool(OmegaConf.select(model_cfg, "rtc_enabled", default=False)),
            rtc_guidance_mode=str(
                OmegaConf.select(model_cfg, "rtc_guidance_mode", default="approx")
            ),
            rtc_guidance_clip=float(
                OmegaConf.select(model_cfg, "rtc_guidance_clip", default=5.0)
            ),
        )
        _install_transforms(model, cfg, config_name)
    elif task == "rl":
        from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig

        config_name = _require_config_name(model_cfg, task)
        noise_logvar = OmegaConf.select(
            model_cfg, "noise_logvar_range", default=[0.08, 0.16]
        )
        rl_cfg = Pi0RLConfig(
            add_value_head=bool(OmegaConf.select(cfg, "add_value_head", default=False)),
            noise_method=str(
                OmegaConf.select(model_cfg, "noise_method", default="flow_ode")
            ),
            noise_level=float(OmegaConf.select(model_cfg, "noise_level", default=0.0)),
            noise_logvar_range=tuple(float(x) for x in noise_logvar),
            joint_logprob=bool(
                OmegaConf.select(model_cfg, "joint_logprob", default=False)
            ),
            ignore_last=bool(OmegaConf.select(model_cfg, "ignore_last", default=False)),
            value_after_vlm=bool(
                OmegaConf.select(model_cfg, "value_after_vlm", default=False)
            ),
            value_vlm_mode=str(
                OmegaConf.select(model_cfg, "value_vlm_mode", default="mean_token")
            ),
            value_head_hidden_sizes=_value_head_hidden_sizes(model_cfg),
            detach_critic_input=bool(
                OmegaConf.select(model_cfg, "detach_critic_input", default=False)
            ),
            chunk_critic_input=bool(
                OmegaConf.select(model_cfg, "chunk_critic_input", default=False)
            ),
            train_expert_only=bool(
                OmegaConf.select(model_cfg, "train_expert_only", default=False)
            ),
            is_nft=bool(OmegaConf.select(model_cfg, "is_nft", default=False)),
            rl_mode=str(OmegaConf.select(model_cfg, "rl_mode", default="default")),
            config_name=config_name,
        )
        model = Pi0RL(
            pi0_config,
            **runtime,
            rl_cfg=rl_cfg,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
        )
        _install_transforms(model, cfg, config_name)
    elif task == "dagger":
        from rlinf.models.embodiment.openpi.tasks.dagger import Pi0DAgger

        config_name = _require_config_name(model_cfg, task)
        model = Pi0DAgger(
            pi0_config,
            **runtime,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
        )
        _install_transforms(model, cfg, config_name)
    elif task == "dsrl":
        from rlinf.models.embodiment.openpi.tasks.dsrl import (
            Pi0DSRL,
            Pi0DSRLConfig,
        )

        config_name = _require_config_name(model_cfg, task)
        train_expert_only = OmegaConf.select(
            model_cfg, "train_expert_only", default=None
        )
        if train_expert_only is not None and not bool(train_expert_only):
            logger.warning(
                "openpi.train_expert_only=False is ignored for task=dsrl; "
                "the Pi0 decoder is always frozen."
            )
        hidden = OmegaConf.select(
            model_cfg, "dsrl_hidden_dims", default=[128, 128, 128]
        )
        dsrl_cfg = Pi0DSRLConfig(
            state_dim=int(OmegaConf.select(model_cfg, "dsrl_state_dim", default=8)),
            action_noise_dim=int(
                OmegaConf.select(model_cfg, "dsrl_action_noise_dim", default=32)
            ),
            num_q_heads=int(
                OmegaConf.select(model_cfg, "dsrl_num_q_heads", default=10)
            ),
            image_latent_dim=int(
                OmegaConf.select(model_cfg, "dsrl_image_latent_dim", default=64)
            ),
            state_latent_dim=int(
                OmegaConf.select(model_cfg, "dsrl_state_latent_dim", default=64)
            ),
            hidden_dims=tuple(int(x) for x in hidden),
        )
        model = Pi0DSRL(
            pi0_config,
            **runtime,
            config_name=config_name,
            state_indices=OmegaConf.select(model_cfg, "state_indices", default=None),
            dsrl_cfg=dsrl_cfg,
        )
        _install_transforms(model, cfg, config_name)
    else:
        raise ValueError(
            f"actor.model.openpi.task={task!r} is not supported; "
            "use 'eval', 'sft', 'rl', 'dagger', or 'dsrl'."
        )

    if full_weights_path is not None:
        load_full_weights(
            model,
            full_weights_path,
            expect_rlt=task in ("sft", "eval")
            and bool(OmegaConf.select(model_cfg, "use_rlt", default=False)),
        )
    elif safetensors_path is not None:
        load_base_safetensors(model, safetensors_path)

    _freeze_after_load(model, task)
    _apply_openpi_param_dtypes(model, target_dtype)

    _install_env_ios(model, cfg)

    from rlinf.models.embodiment.openpi.fused_prefix_layer import (
        apply_fused_prefix_layers,
    )

    apply_fused_prefix_layers(
        model,
        enabled=bool(OmegaConf.select(model_cfg, "enable_fused_prefix", default=False)),
    )

    n_params = sum(param.numel() for param in model.parameters())
    source = full_weights_path if full_weights_path is not None else safetensors_path
    logger.info(
        "openpi[%s]: loaded %s (%.2fB params) from %s precision=%s "
        "num_steps=%s action_horizon=%s action_chunk=%s",
        task,
        pi0_config,
        n_params / 1e9,
        source,
        cfg.precision,
        num_steps,
        action_horizon,
        action_chunk,
    )
    return model


def _freeze_after_load(model, task: str) -> None:
    """Freeze after weights load so ``requires_grad`` is the post-load truth."""
    if task == "rl" and getattr(model, "rl_cfg", None) is not None:
        if model.rl_cfg.train_expert_only:
            frozen = model.freeze_vlm()
            logger.info(
                "openpi[rl]: train_expert_only=True; froze %d parameter "
                "tensors (SigLIP + gemma expert-0) after weight load",
                frozen,
            )
        return
    if task == "dsrl":
        frozen = model.freeze_vlm(freeze_action_expert=True)
        logger.info(
            "openpi[dsrl]: froze %d Pi0 parameter tensors after weight "
            "load; SAC heads remain trainable",
            frozen,
        )


def _apply_openpi_param_dtypes(model, target_dtype) -> None:
    """Apply OpenPI's selective mixed precision after checkpoint load.

    YAML ``precision: null`` (OpenPI default) and ``bf16`` both mean: Gemma /
    SigLIP weights in bf16, RMSNorm + vision stem + action/value heads in fp32.
    A global ``model.to(bf16)`` would also cast those fp32 islands and is the
    source of higher PPO KL versus OpenPI. ``fp32`` keeps the whole net in
    fp32 (SFT).
    """
    import torch

    if target_dtype is None or target_dtype == torch.bfloat16:
        model.to_bfloat16_for_selected_params("bfloat16")
    elif target_dtype == torch.float32:
        model.to_bfloat16_for_selected_params("float32")
    else:
        model.to(target_dtype)

    sample_keys = (
        "img.stem.weight",
        "img.pos_embedding",
        "llm.layers.0.pre_attention_norms.0.scale",
        "llm.layers.0.attn.q_proj.0.weight",
        "action_out_proj.weight",
        "state_proj.weight",
        "value_head.mlp.0.weight",
    )
    named = dict(model.named_parameters())
    parts = [f"{key}={named[key].dtype}" for key in sample_keys if key in named]
    if parts:
        logger.info("openpi param dtypes: %s", ", ".join(parts))


def _pi0_dtype_name(target_dtype) -> str:
    """Map a torch dtype onto ``Pi0Config.dtype`` (embed dtype)."""
    import torch

    if target_dtype is None or target_dtype == torch.bfloat16:
        return "bfloat16"
    if target_dtype == torch.float32:
        return "float32"
    if target_dtype == torch.float16:
        return "float16"
    raise ValueError(
        f"Unsupported openpi dtype {target_dtype!r}; "
        "expected float32, float16, or bfloat16."
    )


def _resolve_action_horizon_and_chunk(cfg, model_cfg) -> tuple[int, int]:
    """Split model horizon from the env-executed chunk.

    ``num_action_chunks`` / ``openpi.action_chunk`` is the env interface.
    The network horizon is ``openpi.action_horizon`` when set, otherwise the
    official OpenPI ``TrainConfig`` for ``config_name``, otherwise
    ``num_action_chunks``.
    """
    from omegaconf import OmegaConf

    chunk = OmegaConf.select(model_cfg, "action_chunk", default=None)
    action_chunk = int(chunk) if chunk is not None else int(cfg.num_action_chunks)

    yaml_horizon = OmegaConf.select(model_cfg, "action_horizon", default=None)
    if yaml_horizon is not None:
        return int(yaml_horizon), action_chunk

    config_name = str(OmegaConf.select(model_cfg, "config_name", default="") or "")
    if config_name:
        from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

        official_horizon = int(
            get_openpi_config(
                config_name,
                model_path=cfg.model_path,
                data_kwargs=_resolve_data_kwargs(cfg),
            ).model.action_horizon
        )
        return official_horizon, action_chunk

    return int(cfg.num_action_chunks), action_chunk


def _require_config_name(model_cfg, task: str) -> str:
    from omegaconf import OmegaConf

    config_name = str(OmegaConf.select(model_cfg, "config_name", default=""))
    if not config_name:
        raise ValueError(
            f"actor.model.openpi.config_name is required for task={task!r} "
            "(it selects the upstream openpi TrainConfig)."
        )
    return config_name


def _value_head_hidden_sizes(model_cfg):
    from omegaconf import OmegaConf

    sizes = OmegaConf.select(model_cfg, "value_head_hidden_sizes", default=None)
    return None if sizes is None else tuple(int(x) for x in sizes)


def _resolve_data_kwargs(cfg):
    from omegaconf import OmegaConf

    data_kwargs = OmegaConf.select(cfg, "openpi_data", default=None)
    if data_kwargs is not None:
        data_kwargs = OmegaConf.to_container(data_kwargs, resolve=True)
    return data_kwargs


_OPENPI_ENV_FIELDS = frozenset(
    {
        "config_name",
        "action_dim",
        "norm_stats_path",
        "adapt_to_pi",
        "extra_delta_transform",
    }
)


def validate_env_cfg(model_cfg: Any, env_name: str, env_model_cfg: Any) -> None:
    """Validate one ``model.envs.<env_name>`` entry for OpenPI."""
    from omegaconf import OmegaConf

    raw_task = OmegaConf.select(model_cfg, "openpi.task", default="sft")
    task = str(raw_task).lower() if raw_task is not None else "sft"
    assert task in ("rl", "eval"), (
        f"model.envs is only supported for OpenPI task 'rl' or 'eval', got {task!r}."
    )
    assert not bool(
        OmegaConf.select(model_cfg, "openpi.short_memory", default=False)
    ), "model.envs is not supported with openpi.short_memory=True."
    unknown = {str(k) for k in env_model_cfg.keys()} - _OPENPI_ENV_FIELDS
    assert not unknown, (
        f"model.envs.{env_name} may set {sorted(_OPENPI_ENV_FIELDS)}, "
        f"got {sorted(unknown)}."
    )
    config_name = env_model_cfg.get("config_name")
    assert isinstance(config_name, str) and config_name.strip(), (
        f"model.envs.{env_name}.config_name must be a non-empty string, "
        f"got {config_name!r}."
    )
    action_dim = env_model_cfg.get("action_dim")
    assert (
        isinstance(action_dim, int)
        and not isinstance(action_dim, bool)
        and action_dim > 0
    ), f"model.envs.{env_name}.action_dim must be a positive int, got {action_dim!r}."
    model_action_dim = int(
        OmegaConf.select(model_cfg, "openpi.model_action_dim", default=32)
    )
    assert action_dim <= model_action_dim, (
        f"model.envs.{env_name}.action_dim ({action_dim}) exceeds "
        f"openpi.model_action_dim ({model_action_dim})."
    )


def _shared_openpi_model_overrides(model, cfg) -> dict[str, Any]:
    """Model overrides aligning each per-env pipeline with the shared network."""
    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        extract_openpi_model_overrides,
    )

    model_cfg = model._config
    overrides: dict[str, Any] = {
        "pi05": bool(model.pi05),
        "action_dim": int(model.action_dim),
        "action_horizon": int(model.action_horizon),
        "paligemma_variant": model_cfg.paligemma_variant,
        "action_expert_variant": model_cfg.action_expert_variant,
    }
    overrides.update(extract_openpi_model_overrides(getattr(cfg, "openpi", None)))
    return overrides


def _install_env_ios(model, cfg) -> None:
    """Install one transform pipeline per ``model.envs`` entry.

    The network stays the one built above. Each entry only changes how that
    env's observations and actions are packed, normalized, and sliced.
    """
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        build_openpi_transforms,
    )

    envs = OmegaConf.select(cfg, "envs", default=None)
    if not envs:
        return
    for name, spec in envs.items():
        validate_env_cfg(cfg, str(name), spec)
    shared_overrides = _shared_openpi_model_overrides(model, cfg)
    data_fields = ("adapt_to_pi", "extra_delta_transform")
    for name, spec in envs.items():
        env_name = str(name)
        config_name = str(spec["config_name"])
        action_env_dim = int(spec["action_dim"])
        data_kwargs = {}
        norm_stats_path = spec.get("norm_stats_path")
        if norm_stats_path:
            data_kwargs["norm_stats_path"] = str(norm_stats_path)
        for field in data_fields:
            if field in spec and spec.get(field) is not None:
                data_kwargs[field] = bool(spec.get(field))
        input_transforms, output_transforms = build_openpi_transforms(
            str(cfg.get("model_path") or ""),
            config_name,
            data_kwargs=data_kwargs or None,
            model_overrides=shared_overrides,
            use_model_path_assets=False,
        )
        model.register_env_io(
            env_name,
            config_name=config_name,
            action_env_dim=action_env_dim,
            transforms=input_transforms,
            output_transforms=output_transforms,
        )
    logger.info(
        "openpi: installed per-env I/O %s on one network (action_horizon=%s)",
        list(envs),
        int(model.action_horizon),
    )


def _install_transforms(model, cfg, config_name: str):
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi.transforms.pipeline import (
        build_openpi_transforms,
        extract_openpi_model_overrides,
    )

    input_transforms, output_transforms = build_openpi_transforms(
        cfg.model_path,
        config_name,
        data_kwargs=_resolve_data_kwargs(cfg),
        model_overrides=extract_openpi_model_overrides(getattr(cfg, "openpi", None)),
        max_token_len=OmegaConf.select(cfg, "openpi.max_token_len", default=None),
    )
    model.setup_transforms(input_transforms, output_transforms)
    return model
