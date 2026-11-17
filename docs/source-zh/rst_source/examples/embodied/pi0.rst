OpenPI 强化学习
===============

.. |huggingface| image:: /_static/svg/hf-logo.svg
   :width: 16px
   :height: 16px
   :class: inline-icon

.. figure:: https://raw.githubusercontent.com/RLinf/misc/main/pic/pi0_icon.jpg
   :align: center
   :width: 35%

   OpenPI π₀ / π₀.₅ 基于流匹配的 VLA 模型。

使用 RLinf 在多种仿真器上对 **π₀** 与 **π₀.₅** 这两类基于流匹配的 VLA 模型做强化学习微调（PPO / GRPO）。方法细节见论文 `πRL: Online RL Fine-Tuning for Flow-Based Vision-Language-Action Models <https://arxiv.org/abs/2510.25889>`__。

需要微调预训练基座权重得到 SFT checkpoint 时，参阅 :doc:`OpenPI 监督微调 <sft_openpi>`。

概览
----------------------------------------

在 LIBERO、ManiSkill、MetaWorld、CALVIN 上用 PPO 或 GRPO 对 π₀ / π₀.₅ 做 RL 微调。

.. grid:: 2 4 4 4
   :gutter: 2

   .. grid-item-card:: 环境
      :text-align: center

      LIBERO · ManiSkill · MetaWorld · CALVIN

   .. grid-item-card:: 算法
      :text-align: center

      PPO · GRPO

   .. grid-item-card:: 任务
      :text-align: center

      Spatial · Object · Goal · Long

   .. grid-item-card:: 硬件
      :text-align: center

      NVIDIA CUDA · :ref:`AMD ROCm · 华为昇腾 CANN · 摩尔线程 MUSA <pi0-hardware>`\ （π₀ / π₀.₅，LIBERO · ManiSkill）

| **你将完成：** 安装 → 下载 SFT checkpoint → 选择配置 → 启动 ``rlinf train`` → 观察 ``env/success_once``。
| **前置条件：** :doc:`安装 </rst_source/start/installation>` · 一个 π₀ / π₀.₅ SFT checkpoint（见下文）。

任务
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

根据环境、任务族以及配置或权重工件选择对应的模型页面。

.. list-table::
   :header-rows: 1
   :widths: 22 24 30 24

   * - 环境
     - 任务 / 套件
     - 配置 / 权重
     - 重点
   * - LIBERO
     - Spatial · Object · Goal · Long
     - ``libero_spatial_ppo_openpi_pi05`` / ``libero_10_grpo_openpi_pi05``
     - 在 LIBERO 操作套件上微调 π0 / π0.5。
   * - ManiSkill3
     - PickCube 及相关任务
     - ``maniskill_ppo_openpi_pi05``
     - 在 ManiSkill3 机器人控制任务上微调 π0.5。
   * - MetaWorld
     - MT50
     - ``metaworld_50_ppo_openpi_pi05``
     - 评测跨 MetaWorld 操作任务的泛化能力。
   * - CALVIN
     - ABC-D
     - ``calvin_abc_d_ppo_openpi_pi05``
     - 训练长程语言条件操作任务。

观测与动作
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 38

   * - 字段
     - 说明
   * - Observation
     - 来自 LIBERO、ManiSkill3、MetaWorld 或 CALVIN 的主视角 / 腕部 RGB 与机器人状态。
   * - Action
     - 7 维连续控制，包括末端位置、旋转和夹爪状态。
   * - Reward
     - PPO / GRPO 使用的环境成功信号或 shaped reward。
   * - Prompt
     - 环境提供的自然语言任务描述，由 VLA processor 消费。

π₀ / π₀.₅ 使用 PPO（actor-critic；GAE、ratio clipping、value clipping、entropy regularization）或 GRPO（基于 *G* 个采样动作的 group-relative advantages）训练。

.. _pi0-hardware:

安装与运行
----------

.. include:: _setup_common.rst

NVIDIA CUDA 支持上方列出的全部四个环境（在下方选择 **π₀** 或 **π₀.₅** 标签页）。AMD ROCm、华为昇腾 CANN 和摩尔线程 MUSA 通过共用平台安装器与 scheduler 设备 API 支持 OpenPI π₀ / π₀.₅ 在 LIBERO 和 ManiSkill 上运行；非 CUDA 后端上的 ManiSkill 使用 CPU simulation，MUSA 还需要厂商模拟器包。

.. tab-set::

   .. tab-item:: π₀
      :sync: pi0

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      **2. 下载模型**

      下载 LIBERO Spatial、Object、Goal 的 SFT checkpoint（也可以从 `ModelScope <https://www.modelscope.cn/models/RLinf/RLinf-Pi0-SFT-Spatial-Object-Goal>`__ 下载），或从下表选择其他环境的预训练权重：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT --local-dir ./RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT

      .. list-table:: **π₀ 模型列表**
         :header-rows: 1
         :widths: 15 25 15 12 12

         * - 环境
           - 任务说明
           - SFT Model
           - Flow-SDE
           - Flow-Noise

         * - LIBERO
           - Spatial, Object, Goal
           - |huggingface| `SFT Model <https://huggingface.co/RLinf/RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT>`__
           - -
           - -

         * - LIBERO
           - Long
           - |huggingface| `SFT Model <https://huggingface.co/RLinf/RLinf-Pi0-LIBERO-Long-SFT>`__
           - -
           - -

         * - ManiSkill3
           - 多任务
           - |huggingface| `38.4% <https://huggingface.co/RLinf/RLinf-Pi0-ManiSkill-25Main-SFT>`__
           - |huggingface| `78.8% <https://huggingface.co/RLinf/RLinf-Pi0-ManiSkill-25Main-RL-FlowSDE>`__
           - |huggingface| `77.8% <https://huggingface.co/RLinf/RLinf-Pi0-ManiSkill-25Main-RL-FlowNoise>`__

         * - MetaWorld
           - MT50
           - |huggingface| `50.8% <https://huggingface.co/RLinf/RLinf-Pi0-MetaWorld-SFT>`__
           - |huggingface| `78.1% <https://huggingface.co/RLinf/RLinf-Pi0-MetaWorld-RL-FlowSDE>`__
           - |huggingface| `85.8% <https://huggingface.co/RLinf/RLinf-Pi0-MetaWorld-RL-FlowNoise>`__

         * - CALVIN
           - ABC-D
           - |huggingface| `57.5% <https://huggingface.co/RLinf/RLinf-Pi0-CALVIN-ABC-D-SFT>`__
           - |huggingface| `61.7% <https://huggingface.co/RLinf/RLinf-Pi0-CALVIN-ABC-D-RL-FlowSDE>`__
           - |huggingface| `59.9% <https://huggingface.co/RLinf/RLinf-Pi0-CALVIN-ABC-D-RL-FlowNoise>`__

      .. include:: _model_path.rst

      **3. 启动训练**

      ``examples/embodiment/config/`` 下自带以下 π₀ LIBERO 配置（自定义 GPU 分配参阅 :doc:`Placement <../../concepts/placement>`）：

      .. list-table::
         :header-rows: 1
         :widths: 30 70

         * - 配方
           - 配置文件
         * - π₀ + PPO（Spatial / 快速上手）
           - ``libero_spatial_ppo_openpi.yaml`` · ``libero_spatial_ppo_openpi_quickstart.yaml``
         * - π₀ + PPO / GRPO（LIBERO-10）
           - ``libero_10_ppo_openpi.yaml`` · ``libero_10_grpo_openpi.yaml``

      启动 LIBERO Spatial PPO 训练：

      .. code-block:: bash

         rlinf train libero_spatial_ppo_openpi

      显存较小时改传 ``libero_spatial_ppo_openpi_quickstart``。独立评测见 :doc:`评测 <../../evaluations/index>`。

   .. tab-item:: π₀.₅
      :sync: pi05

      **1. 安装环境**

      .. code-block:: bash

         git clone https://github.com/RLinf/RLinf.git && cd RLinf
         pip install rlinf-cli
         rlinf install embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      **2. 下载模型**

      下载 LIBERO SFT checkpoint（覆盖 Spatial、Object、Goal、Long），或从下表选择其他环境的预训练权重：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

      .. list-table:: **π₀.₅ 模型列表**
         :header-rows: 1
         :widths: 15 25 15 12 12

         * - 环境
           - 任务说明
           - SFT Model
           - Flow-SDE
           - Flow-Noise

         * - LIBERO
           - Spatial, Object, Goal, Long
           - |huggingface| `SFT Model <https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-SFT>`__
           - -
           - -

         * - ManiSkill3
           - 多任务
           - |huggingface| `40.1% <https://huggingface.co/RLinf/RLinf-Pi05-ManiSkill-25Main-SFT>`__
           - |huggingface| `90.9% <https://huggingface.co/RLinf/RLinf-Pi05-ManiSkill-25Main-RL-FlowSDE>`__
           - |huggingface| `89.7% <https://huggingface.co/RLinf/RLinf-Pi05-ManiSkill-25Main-RL-FlowNoise>`__

         * - MetaWorld
           - MT50
           - |huggingface| `43.8% <https://huggingface.co/RLinf/RLinf-Pi05-MetaWorld-SFT>`__
           - |huggingface| `70.7% <https://huggingface.co/RLinf/RLinf-Pi05-MetaWorld-RL-FlowSDE>`__
           - |huggingface| `66.1% <https://huggingface.co/RLinf/RLinf-Pi05-MetaWorld-RL-FlowNoise>`__

         * - CALVIN
           - ABC-D
           - |huggingface| `61.3% <https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT>`__
           - |huggingface| `87.0% <https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowSDE>`__
           - |huggingface| `84.5% <https://huggingface.co/RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowNoise>`__

      .. include:: _model_path.rst

      **3. 启动训练**

      ``examples/embodiment/config/`` 下自带以下 π₀.₅ LIBERO 配置（自定义 GPU 分配参阅 :doc:`Placement <../../concepts/placement>`）：

      .. list-table::
         :header-rows: 1
         :widths: 30 70

         * - 配方
           - 配置文件
         * - π₀.₅ + PPO（Spatial）
           - ``libero_spatial_ppo_openpi_pi05.yaml``
         * - π₀.₅ + PPO / GRPO（LIBERO-10）
           - ``libero_10_ppo_openpi_pi05.yaml`` · ``libero_10_grpo_openpi_pi05.yaml``

      启动 LIBERO-10 PPO 训练：

      .. code-block:: bash

         rlinf train libero_10_ppo_openpi_pi05

      独立评测见 :doc:`评测 <../../evaluations/index>`\ （π₀.₅ 还支持通过 :doc:`RTC <../../guides/rtc>` 重叠推理与动作执行以隐藏延迟）。

   .. tab-item:: AMD ROCm
      :sync: rocm

      ROCm 使用 PyTorch 的 CUDA 兼容 API，因此 OpenPI 可直接使用共用的 AMD accelerator 与安装路径。

      **1. 安装环境（LIBERO）**

      .. include:: _amd_libero.rst

      进入容器后，或直接在已安装 ROCm 的宿主机上，创建 OpenPI LIBERO 环境（省略 ``--rocm`` 可自动检测已安装版本）：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform amd --rocm 6.4 embodied --model openpi --env libero && source .venv/bin/activate

      **2. 下载模型**

      下载 π₀.₅ LIBERO SFT checkpoint（或从 **π₀** / **π₀.₅** 标签页的模型列表选择其他权重）：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

      .. include:: _model_path.rst

      **3. 启动 LIBERO 训练**

      在 ``examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml`` 中设置模型路径，并在已激活环境中启用软件渲染（受支持的 Radeon GPU 可改用 ``egl``）：

      .. include:: _libero_osmesa.rst

      .. code-block:: bash

         rlinf train libero_10_ppo_openpi_pi05

      **在 AMD ROCm 上运行 ManiSkill**

      安装 OpenPI 的 ManiSkill + LIBERO 组合环境：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform amd --rocm 6.4 embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      配置 CPU simulation：

      .. include:: _maniskill_non_cuda.rst

      π₀.₅ 需要下载 ``RLinf/RLinf-Pi05-ManiSkill-25Main-SFT``，并在 ``examples/embodiment/config/maniskill_ppo_openpi_pi05.yaml`` 中设置模型路径（π₀ 改用 ``maniskill_ppo_openpi.yaml``）。按可用设备调整 placement 与 batch size 后启动训练：

      .. code-block:: bash

         rlinf train maniskill_ppo_openpi_pi05

   .. tab-item:: 华为昇腾 CANN
      :sync: ascend

      使用昇腾 LIBERO 容器，或在已安装 CANN 和 NPU 驱动的宿主机上运行。

      **1. 安装环境（LIBERO）**

      .. include:: _ascend_libero.rst

      已发布的 LIBERO 镜像不包含 OpenPI 环境。可以在容器内创建，也可以直接在昇腾宿主机上运行相同命令（会安装匹配的 ``torch-npu`` 并跳过 CUDA flash-attention）：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform ascend embodied --model openpi --env libero && source .venv/bin/activate

      .. include:: _ascend_torch.rst

      **2. 下载模型**

      下载 π₀.₅ LIBERO SFT checkpoint（或从 **π₀** / **π₀.₅** 标签页的模型列表选择其他权重）：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

      .. include:: _model_path.rst

      **3. 启动 LIBERO 训练**

      在 ``examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml`` 中设置模型路径，并在已激活环境中启用软件渲染：

      .. include:: _libero_osmesa.rst

      .. code-block:: bash

         rlinf train libero_10_ppo_openpi_pi05

      **在华为昇腾 CANN 上运行 ManiSkill**

      安装 OpenPI 的 ManiSkill + LIBERO 组合环境：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform ascend embodied --model openpi --env maniskill_libero && source .venv/bin/activate

      配置 CPU simulation：

      .. include:: _maniskill_non_cuda.rst

      π₀.₅ 需要下载 ``RLinf/RLinf-Pi05-ManiSkill-25Main-SFT``，并在 ``examples/embodiment/config/maniskill_ppo_openpi_pi05.yaml`` 中设置模型路径（π₀ 改用 ``maniskill_ppo_openpi.yaml``）。按可用设备调整 placement 与 batch size 后启动训练：

      .. code-block:: bash

         rlinf train maniskill_ppo_openpi_pi05

      **NPU 融合算子**

      Gemma 结构里有三处可以换成 CANN 融合算子，替代可移植实现中展开成多个算子的写法。三个开关默认都关闭：可移植实现是所有数值对照的基准，而融合算子值多少取决于具体任务跑在什么序列长度上。

      ``actor.model.openpi.npu_fused_attention`` 把 attention 换成 ``npu_fusion_attention``。可移植实现用 float32 算 attention logits，再与 mask 比较并做 softmax，过程中会物化若干个形状为 ``(batch, kv_heads, groups, queries, keys)`` 的张量；融合算子一个都不物化，并且直接读 grouped-query 布局，不需要把 KV head 扩展到 query head 的数量。

      ``actor.model.openpi.npu_fused_rms_norm`` 把非 adaptive 的 norm 换成 ``npu_rms_norm``。action expert 的 adaptive norm 保持可移植实现：它在归一化之后用 float32 施加 scale 与 shift，而融合算子返回输入 dtype，走融合路径会在 affine 之前就先舍入。

      ``actor.model.openpi.npu_fused_rope`` 把 RoPE 的旋转换成 ``npu_rotary_mul``。只有旋转走融合，cos/sin 表仍然每次调用重建——Pi0.5 的 position 来自对 validity mask 的累加和，所以表取决于一个 batch 带多少 padding。这也是它只对长 prefix 有效、对短 suffix 无效的原因：后者的开销全部在建表上。

      ``actor.model.openpi.skip_masked_images`` 不是融合算子开关，也不限于 Ascend。一个任务填充的图像槽位少于配置的 ``num_images_in_input`` 时，没填的那个槽位仍然会过一遍视觉 encoder，而它的输出随后会被乘掉。在 encoder 冻结、且已经有一个同形状的槽位被编码过的情况下，这个开关改为直接给出零嵌入：prefix 逐位一致，encoder 少调一次。它需要 encoder 冻结，所以默认关闭。

      四个开关都从 actor 的 model 配置读取，并通过承载 ``actor.model`` 其余字段的同一次 merge 传到 rollout worker，因此一处 override 覆盖两个 worker：

      .. code-block:: bash

         rlinf train libero_spatial_ppo_openpi_pi05 \
           actor.model.openpi.npu_fused_attention=true \
           actor.model.openpi.npu_fused_rms_norm=true \
           actor.model.openpi.npu_fused_rope=true \
           actor.model.openpi.skip_masked_images=true

      两条 attention 路径可能产生分歧的地方，是一个完全无处可看的 query 行。可移植实现给被屏蔽的 logits 填的是一个有限负数而不是 ``-inf``，所以这样的行 softmax 之后是均匀分布，返回的是 value 的均值而不是零。``npu_fusion_attention`` 复现了这个行为，这也是这里选它作为融合实现的原因；可移植 kernel 对同样的输入返回零。

      三个融合算子开关都不是 bit-exact，打开之前值得知道它们与可移植路径差多少。在固定的 LIBERO observation 上、固定全部随机流之后，attention 与 norm 两个算子同时开启时采样 action 的相对 L2 为 3.5e-3、value 为 7.5e-3、全部可训练参数的梯度为 1.1e-2，而 log-probability 停在 1.5e-7——也就是说采样链没有变，差异就是这两个 kernel 自身的舍入。非 adaptive norm 的差异是其输出量级上的一个 bfloat16 ULP。

   .. tab-item:: 摩尔线程 MUSA
      :sync: musa

      MUSA 通过启用 system site-packages 的虚拟环境复用镜像中的 Python、PyTorch 与 ``torch_musa``。安装器会保留这些厂商包，并跳过仅支持 CUDA 的依赖。

      **1. 安装环境（LIBERO）**

      .. include:: _musa_libero.rst

      进入容器后，创建 OpenPI LIBERO 环境：

      .. code-block:: bash

         pip install rlinf-cli
         rlinf install --platform musa embodied --model openpi --env libero && source .venv/bin/activate

      若 Transformers 模型路径指定 ``attn_implementation: flash_attention_2``，但 Transformers 无法检测厂商包，请改用 ``sdpa``。

      **2. 下载模型**

      下载 π₀.₅ LIBERO SFT checkpoint（或从 **π₀** / **π₀.₅** 标签页的模型列表选择其他权重）：

      .. code-block:: bash

         hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir ./RLinf-Pi05-LIBERO-SFT

      .. include:: _model_path.rst

      **3. 启动 LIBERO 训练**

      在 ``examples/embodiment/config/libero_10_ppo_openpi_pi05.yaml`` 中设置模型路径，并在已激活环境中启用软件渲染：

      .. include:: _libero_osmesa.rst

      .. code-block:: bash

         rlinf train libero_10_ppo_openpi_pi05

      **在摩尔线程 MUSA 上运行 ManiSkill**

      使用厂商模拟器镜像及其中已有的 OpenPI 环境：

      .. include:: _musa_maniskill.rst

      .. code-block:: bash

         source switch_env openpi

      配置 CPU simulation：

      .. include:: _maniskill_non_cuda.rst

      π₀.₅ 需要下载 ``RLinf/RLinf-Pi05-ManiSkill-25Main-SFT``，并在 ``examples/embodiment/config/maniskill_ppo_openpi_pi05.yaml`` 中设置模型路径（π₀ 改用 ``maniskill_ppo_openpi.yaml``）。按可用设备调整 placement 与 batch size 后启动训练：

      .. code-block:: bash

         rlinf train maniskill_ppo_openpi_pi05

.. dropdown:: 进阶配置（可选）

   **OpenPI 模型与流式 RL 参数**

   - **执行块长度与网络 horizon**：``num_action_chunks`` / ``openpi.action_chunk`` 控制环境实际执行的步数；网络 ``action_horizon`` 默认取自 ``openpi.config_name`` 对应的官方 ``TrainConfig``\ （``pi0_libero`` 为 ``50``，``pi05_libero`` 为 ``10``）。checkpoint 的 horizon 与该配置不同时，再覆写 ``openpi.action_horizon``。
   - **π₀.₅ 开关与 critic 位置**：用 ``openpi.config_name``\ （如 ``pi05_libero``）和 ``actor.model.pi05: True`` 启用 π₀.₅。π₀.₅ PPO 应设 ``openpi.value_after_vlm: True``，将 critic 接在 VLM 输出之后。
   - **加噪方式与去噪步数**：用 ``num_steps`` 调整流匹配步数；``openpi.noise_method`` 支持 `flow_sde <https://arxiv.org/abs/2505.05470>`__\ （``noise_level: 0.5``、``joint_logprob: False``、``algorithm.entropy_bonus: 0.0``，示例见 ``libero_spatial_ppo_openpi.yaml``）和 `flow_noise <https://arxiv.org/abs/2505.22094>`__\ （``noise_logvar_range: [0.08, 0.16]``、``joint_logprob: True``、``algorithm.entropy_bonus: 0.005``，示例见 ``maniskill_ppo_openpi.yaml``）。
   - **内核编译**：``actor.model.openpi.torch_compile`` 为 ``True`` 且 Python 环境包含 ``triton`` 模块时，OpenPI 会用 ``torch.compile`` 编译激活函数、旋转位置编码和门控残差更新等计算（π₀.₅ 模板默认开启；未安装 Triton 的后端保持 eager 执行）。若已安装 Triton 但 Inductor 无法运行（例如使用 Isaac Sim），在实验 YAML 中将其设为 ``False``：

     .. code-block:: yaml

        actor:
          model:
            openpi:
              torch_compile: False

   **LoRA 与 FSDP 分片**

   - 对 VLM 做 LoRA 微调时，设置 ``actor.model.is_lora: True`` 与 ``actor.model.lora_rank: 8``。RL 配方保持 ``gradient_checkpointing: False``\ （SFT 与在线 DAgger 支持 ``gradient_checkpointing: True`` 配合 ``gradient_checkpointing_use_reentrant: False``，见 :doc:`sft_openpi`）。
   - OpenPI 支持 FSDP1 的 ``no_shard``、``shard_grad_op`` 和 ``full_shard``。设置 ``actor.fsdp_config.sharding_strategy: full_shard`` 与 ``actor.fsdp_config.use_orig_params: true`` 可在 actor 各 rank 间分片训练状态，同时保留配方原有的混合精度配置。

   **最小测试配置与 OOM 排查**

   ``libero_spatial_ppo_openpi_quickstart.yaml`` 下调了 ``env.train.rollout_epoch``\ （8 → 2）、``env.train.total_num_envs``\ （64 → 32）、``actor.micro_batch_size``\ （128 → 64）、``actor.global_batch_size``\ （2048 → 256）和 ``actor.optim.lr``\ （5e-6 → 1e-6），并开启 actor 与 rollout 的 offload。在 4 张 H100 上，同等墙钟时间内的收敛效果与标准配置接近：

   .. image:: https://github.com/user-attachments/assets/80d098f6-5286-4ff4-89be-547f43a4dc86
      :alt: 最小测试案例对比
      :width: 95%
      :align: center

   如果仍出现 OOM：

   - **rollout 阶段 OOM**：将渲染后端从 ``egl`` 换为 ``osmesa``，把 ``env.train.total_num_envs`` 减半（32 → 16）并将 ``env.train.rollout_epoch`` 翻倍（2 → 4），确认开启 ``actor.enable_offload: True``。
   - **actor 阶段 OOM**：调小 ``actor.micro_batch_size``\ （64 → 32），保证 ``actor.global_batch_size`` 为 ``micro_batch_size`` × GPU 数量的整数倍，并开启 ``rollout.enable_offload: True``。

   **独立子任务评测脚本**

   需要输出与官方 ``openpi`` 一致的子任务成功率，或评测 MetaWorld（暂不支持 ``env.eval.auto_reset=True``）时，可使用 `toolkits/standalone_eval_scripts/openpi/README.md <https://github.com/RLinf/RLinf/blob/main/toolkits/standalone_eval_scripts/openpi/README.md>`__ 中的独立脚本。

可视化与结果
----------------------------------------

执行 ``tensorboard --logdir ./logs --port 6006`` 启动 TensorBoard，关注任务成功率指标 ``env/success_once``。传入 ``env.eval.video_cfg.save_video=True`` 可保存评估视频，完整指标与日志后端说明见 :doc:`训练指标 <../../reference/metrics>`。

LIBERO 结果
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

我们在 LIBERO 环境中使用 PPO 和 GRPO 训练了 π₀ 和 π₀.₅。通过 RL 训练所获得的结果如下：

.. list-table:: **π₀ 在 LIBERO 环境中的训练结果**
   :header-rows: 1

   * - Model
     - Spatial
     - Object
     - Goal
     - Long
     - Average
     - Δ Avg.

   * - π₀ (few-shot)
     - 65.3%
     - 64.4%
     - 49.8%
     - 51.2%
     - 57.6%
     - ---

   * - +GRPO
     - 97.8%
     - 97.8%
     - 83.2%
     - 81.4%
     - 90.0%
     - +32.4

   * - +PPO
     - **98.4%**
     - **99.4%**
     - **96.2%**
     - **90.2%**
     - **96.0%**
     - **+38.4**

.. list-table:: **π₀.₅ 在 LIBERO 环境中的训练结果**
   :header-rows: 1

   * - Model
     - Spatial
     - Object
     - Goal
     - Long
     - Average
     - Δ Avg.

   * - π₀.₅ (few-shot)
     - 84.6%
     - 95.4%
     - 84.6%
     - 43.9%
     - 77.1%
     - ---

   * - +GRPO
     - 97.4%
     - 99.8%
     - 91.2%
     - 77.6%
     - 91.5%
     - +14.4

   * - +PPO
     - **99.6%**
     - **100%**
     - **98.8%**
     - **93.0%**
     - **97.9%**
     - **+20.8**

MetaWorld 结果
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
有关 MetaWorld 结果，请查看 :doc:`MetaWorld 页面 <metaworld>`。


CALVIN 结果
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
有关 CALVIN 结果，请查看 :doc:`CALVIN 页面 <calvin>`。
