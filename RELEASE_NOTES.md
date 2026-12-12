# Physical AI Kit -- RLinf Release Note

版本 `0.4.0-bytedance`（2026-12-11）。本版本基于上游 `RLinf/RLinf` 的 `main` 分支提交
[`534de60e`](https://github.com/RLinf/RLinf/commit/534de60e)（#2083，2026-12-10），完整继承该提交为止的上游模型、环境、算法与系统能力，并在其上提供昇腾 950PR 训练、异构远程仿真、部署与性能优化。

| 项 | 取值 |
|---|---|
| NVIDIA 镜像 | `ai-containers-cn-beijing.cr.volces.com/physicalai/rlinf:8220c5dcb834382bca034b517b8d96d6697e51dd` |
| 昇腾 950PR 镜像 | `ai-containers-cn-beijing.cr.volces.com/physicalai/rlinf-npu:8220c5dcb834382bca034b517b8d96d6697e51dd` |
| Helm Chart | `2.0.0`（appVersion `0.4.0-bytedance`） |

部署与训练步骤见 [快速上手文档](QUICKSTART.md)。

## 新功能

### 昇腾 950PR 上的具身强化学习

Pi0.5 与 GR00T N1.7 可以在昇腾 950PR 上完成强化学习训练：同步 PPO / GRPO 与 async PPO 都已跑通，覆盖 LIBERO 与 ManiSkill 两类仿真。设备调用统一走 worker 的平台层，async actor 的归一化、统计 dtype 与 micro batch 落卡也按平台适配，`rlinf-npu` 镜像预装 CANN 与各模型虚拟环境。

两个模型的瓶颈不同，优化路线也不同：

- **Pi0.5**：时间在模型计算。昇腾融合算子（`npu_fused_attention`、`npu_fused_rms_norm`、`npu_fused_rope`）加上 `skip_masked_images` 与 `skip_reset_renders`，4 卡端到端 **1.273 倍**（57.41 ± 0.18 → 45.11 ± 0.05 秒/迭代，133.8 → 170.3 环境 step/s）。训推两个阶段合计耗时降约 28%（1 卡 32.0 → 23.1 s，4 卡 34.1 → 24.5 s，8 卡 35.4 → 25.7 s）。
- **GR00T N1.7**：时间在环境。关闭双边 offload、FSDP 改用 `shard_grad_op`、`skip_reset_renders` 少渲染，4 卡端到端 **1.542 倍**（59.47 ± 3.59 → 38.58 ± 0.43 秒/迭代，68.9 → 106.2 环境 step/s）。该模型尚未接入昇腾融合算子。
- **ManiSkill**：950PR 没有 GPU 物理，退回 CPU 物理加软件光栅化，一个进程一个 env、每卡开多个进程：1 卡可开 40 个 env（6.40 样本/s），整机 16 卡受 CPU 核数限制、每卡约 12 个（3.65 样本/s/卡）。

推荐配置随仓库提供：`tests/e2e_tests/embodied/libero_spatial_ppo_openpi_pi05_ascend.yaml`、`libero_spatial_ppo_gr00t_n1d7_ascend.yaml` 与 `maniskill_ppo_openpi_pi05_ascend.yaml`。逐项消融、算子级与阶段级数据见 [950PR 性能报告](docs/performance/pi05_gr00t_ascend950pr.md)。

### 异构远程仿真（HeteroPulse 0.2.0）

训练卡不一定有图形栈或 GPU 物理。远程仿真层把仿真工作卸载到另一台带 NVIDIA 卡的机器上，通信走自研的 HeteroPulse 0.2.0 库，按仿真器的缺口提供两种切法：

- **渲染远程**（LIBERO 等 MuJoCo 系）：物理、观测与 reset 留在训练机，只把每帧的 `mjr_render` 交给渲染服务，画面与在渲染卡上本地渲染逐位一致。配置 `env.<split>.remote_render.address`，服务端用 `heteropulse-render` 启动，不需要安装 RLinf 与仿真资产。
- **整 env 远程**（ManiSkill，物理本身要 GPU）：整个仿真器在 env 服务上运行，训练机的 env worker 只转发动作与观测，每个动作 chunk 只回传最后一步。配置 `env.<split>.remote.address`，服务端用 `python -m rlinf.envs.remote.env_server` 启动，一个会话一个进程，断连即释放 GPU。

两端握手时比对 env 代码哈希，服务端会话由客户端 RNG 播种，`runner.deterministic` 同步生效；远程耗时按步记录在 `time/env/env/remote_*` 与 `remote_render_*` 指标下。HeteroPulse 0.2.0 已预装进本版本镜像的各具身 venv。完整用法见仓库文档的 remote_render 与 remote_env 两篇指南。

950PR 配 NVIDIA 仿真卡的实测（16 卡整机，详见 [远程仿真报告](docs/performance/remote_sim_ascend950pr.md)）：

| 场景 | 切法 | 配比 | 结果 |
|---|---|---|---|
| Pi0.5 × LIBERO | 渲染远程 | 16 张 950PR 共用 1 张 L20 或 4090 | 每卡 9.8～9.9 样本/s，是同构软渲染的 2.3 倍；env 段从 50.1 s 降到 10.4 s，每步 38.8 s |
| GR00T × LIBERO | 渲染远程 | 16 张 950PR 共用 1 张渲染卡 | 每卡 1.42～1.50 样本/s，约为同构的 2 倍；渲染需求只有 Pi0.5 的一半，六种实测卡型都带得动 |
| Pi0.5 × ManiSkill | 整 env 远程 | 2 张 950PR 共用 1 张 4090（开 MPS） | 每卡 4.68 样本/s，比同构整机的每卡 3.65 快 28%；8 卡配 4 张 4090 实测每卡 4.51 |

几条配比经验：Pi0.5 的 LIBERO 渲染一张 L20 或 4090 就能带满整台 950PR（整机峰值约 6,000 帧/s，这两种卡单卡上限 6,500～6,700 帧/s）；ManiSkill 一个 40 env 会话约占 8.6～8.9 GB 显存，开 MPS 后两个会话共卡 env 段只慢 11～25%；950PR 卡数少时不必外挂，1 卡开 40 个 CPU env（6.40 样本/s）比挂一张 4090 还快。

### 模型与环境优化

- GR00T N1.7 的 LIBERO 示例只渲染动作 chunk 末步的画面，训练用不到的中间帧不再绘制。
- 重配置任务时并行重建 LIBERO 环境，缩短批量 reset 的等待。
- GR00T N1.7 的 backbone 固定使用 SDPA attention，避免按环境自动选择带来的数值与性能波动。
- async PPO 下 GR00T N1.6 / N1.7 使用 rollout 时的 logprobs 参与重要性采样，修正此前重算 logprobs 造成的偏差。
- 具身 worker 统一播种，新增 `runner.deterministic`，本地与远程仿真都可复现。

### 默认使用火山引擎软件源

下游 Docker 镜像默认将 Ubuntu APT 和 pip 切换到火山引擎镜像，降低国内网络环境下安装系统包和 Python 依赖的等待时间及失败率。镜像构建复用下载缓存，重复构建不再重复拉取。

### 预装 oniond，支持 TOS 高速下载

镜像默认预装 `oniond`（`onion-ai-data`），可从火山引擎 TOS 高速拉取模型和数据资产。主流模型（Pi0.5、GR00T）及对应仿真资产（LIBERO、ManiSkill 等）都已经接入。

### RLinf Dashboard

自研的训练可视化面板，以 Sidecar 容器随训练环境一同部署，只读挂载日志目录，扫描 `_rlinf/runs/` 与 TensorBoard 曲线，无需引入 RLinf 依赖即可独立运行。

面板提供运行列表、概览、指标、视频、事件与多 run 对比六个视图，指标按 embodied 模板分组，核心指标为 `env/success_once`。支持 HTTP Basic 认证与中英文界面切换；通过 API 网关对外发布时强制要求启用认证，避免无鉴权页面暴露到公网。

### 一键部署 Helm Chart

Helm Chart 一次安装即可拉起训练容器、面板 Sidecar、持久卷与可选的 API 网关入口。源码、模型、日志与 checkpoint 统一落在 `/workspace` 持久卷，Pod 重建后不丢失。本版本 Chart 升级到 `2.0.0`，模板与取值不变，可从 0.4.x 直接 `helm upgrade`。

### SO101 机械臂的 real2sim 强化学习

SO101（SO-ARM101）低成本 6 自由度机械臂的 real2sim 任务：依据实测几何与录制的 LeRobot 数据集，在 ManiSkill 中重建真实抓取摆放工作台（`SO101GrabRedCube-v1`），并在其上对 Pi0.5 做 PPO 微调。任务工作在关节空间，策略输出的 6 维动作直接对应机械臂关节，观测包含前视与腕部两路相机。

随附的配置有三项偏离 π-RL 默认配方，都在该任务上做过对照：动作块长度取 10（等于检查点的 action horizon）、`noise_logvar_range` 取 `[0.02, 0.04]`（`flow_noise` 实际读取的字段）、每轮恰好一次更新。默认组合在该任务上会崩塌，确定性评测在第 9 步跌到 7%，因此这三项应视为任务要求而非调参旋钮。

### LeRobot 检查点互转

LeRobot 与 RLinf 的 Pi0.5 检查点布局不同，直接加载会失败，需要先转换。检查点转换器提供两个方向的模式，覆盖「拿 LeRobot 的策略进来训」和「把训好的策略交回真机」这两件事。

`lerobot_to_openpi_pytorch` 把 LeRobot 的 `pi05` 检查点转成 RLinf 所加载的布局。LeRobot 微调是为新机器人得到 Pi0.5 策略的常见做法，公开发布的 Pi0.5 检查点也大多是这个格式，而两处差异都不会报错：键名带 LeRobot 的 `model.` 前缀，加载走 `strict=False`，不匹配时会静默丢弃全部权重，策略实际跑在随机初始化上；归一化统计量存放在 `*_normalizer_processor.safetensors` 中，而 openpi 需要的是 `norm_stats.json`。两者转换器都会处理。

`sft_to_lerobot` 是它的逆向，把 RLinf 的检查点导出成 LeRobot 布局，交给 LeRobot 的异步推理栈部署，机器人侧因此可以直接用现成的 `robot_client`，不必自己写控制循环。权重部分是纯键名重写，两个方向往返后逐位一致；真正需要留意的是随权重同行的元数据，它们会被**原样带过来**而不是转换出错，且同样不报错：RL 专用参数在 LeRobot 侧没有位置，会被丢弃；绑定的 `embed_tokens.weight` 以模板为准；推理去噪步数必须取 RLinf 的 4 而非 LeRobot 默认的 10，沿用默认值等于导出了另一个策略，在 SO101 上实测每个关节的误差差约 26%；模板自带的归一化统计量来自它自己的数据集，必须用导出策略所属血统的统计量覆盖。转换后的键集会与模板核对，任何缺失、多余或形状不符都会让转换器拒绝写出。

连同既有模式，转换器现覆盖七种转换方向：

```text
python -m rlinf.utils.ckpt_convertor.openpi.convert --mode <mode> ...

    jax_to_openpi              JAX Pi0/Pi05 checkpoint -> OpenPI layout
    openpi_pytorch_to_openpi   OpenPI PyTorch layout -> OpenPI layout
    sft_to_openpi              RLinf SFT full_weights.pt -> OpenPI layout
    openpi_to_openpi_pytorch   OpenPI layout -> OpenPI PyTorch layout
    sft2deploy                 RLinf SFT -> OpenPI PyTorch deploy full_weights.pt
    lerobot_to_openpi_pytorch  LeRobot pi05 checkpoint -> OpenPI PyTorch layout
    sft_to_lerobot             RLinf SFT checkpoint -> LeRobot pi05 layout
```

需要说明的是，两个方向都验证过无损，但往返一致只能说明两个映射互为逆运算，无法排除 openpi 与 LeRobot 的分位数归一化约定存在差异——这类差异会在往返中相互抵消，却仍然在真机上是错的。上硬件之前应对导出结果做一次离线评测，确认它能复现源检查点的成绩。

完整说明见 `--help` 与 `--mode <mode> --help`，用法与注意事项见 [检查点转换器说明](rlinf/utils/ckpt_convertor/openpi/README.md)。

## 功能增强

### π₀.₅ Fused Prefix Kernel

π₀.₅ 新增可选的 fused prefix decoder kernel，将 PaliGemma 前缀侧的 decoder layer 替换为 Triton 实现，同时保持 checkpoint 参数命名、FSDP 封装、prefix cache 和 backward 兼容。当前实现是 flash attention 版本：additive mask 直接进入 kernel，前向与反向都不再落地 `[B, Hq, S, S]` 的分数矩阵，也不再依赖外部 `flash_attn`。

在单机 8 张 H20 的四个场景（LIBERO colocated 8 卡 / 4 卡、LIBERO disaggregated 4+4、ManiSkill disaggregated 4+4）中，每组重复 2 次，actor 训练耗时 `time/actor_training` 一致下降 **5.4% 至 7.3%**，全部区间（基于 run 间方差）不跨零。colocated 下 8 卡为 −5.4%、4 卡为 −6.2%，收益随卡数略有缩水。kernel 级测试中，带 mask 的前向峰值激活显存下降 15% 至 24%，构建 prefix cache 的峰值显存下降 32% 至 39%。

**显存收益仅限前向。** 上述显存数字测于 `train_expert_only: true`，此时 `freeze_vlm()` 使融合层只执行前向。若改为可训练 prefix，梯度流经融合层后显存不降反升：实测在 95 GB 卡上 micro batch 取 8、4、1 均 OOM（峰值与 batch 无关），而未融合实现 81 GB 即可运行。该场景下不应启用 fused。手写 backward 本身可正常执行，问题在显存而非正确性。

该能力默认关闭，通过 `actor.model.openpi.enable_fused_prefix=true` 启用。

### π₀.₅ Rollout 图编译

rollout 侧的 torch.compile 支持，仅编译 rollout inference，actor training 保持 eager 模式。在 8 张 H20 的四个场景中，rollout 推理耗时 `time/rollout/predict` 下降 **10.9% 至 14.0%**，对 actor 训练无影响（LIBERO colocated 4 卡与 8 卡分别为 −14.0% 与 −12.4%）。

端到端收益小于阶段收益，取决于 rollout 是否是瓶颈：ManiSkill disaggregated 4+4 下稳态 step time 下降 6.63%，LIBERO colocated 8 卡下为 1.95%，LIBERO disaggregated 4+4 下 rollout 不在关键路径上，端到端无收益。首次运行包含约 53 至 59 秒的编译预热开销，短任务应结合总墙钟时间评估收益。

该能力默认关闭，通过 `+rollout.enable_torch_compile=true` 与 `+rollout.torch_compile_mode=default` 启用。

### fused kernel 与图编译的作用域拆分

rollout 的模型配置由 actor 深拷贝而来，两项优化直接叠加时会同时落在 rollout 上并互相抵消：融合层的自定义 autograd Function 无法被 torch.compile 追踪，rollout 推理收益从 12% 掉到 0% 至 2%。新增 `+rollout.model.openpi.enable_fused_prefix=false`，可让 actor 用 fused、rollout 用 compile，两侧收益同时保留。

### Async PPO 权重同步重叠

Async PPO 支持通过 `+actor.sync_weight_no_wait=true` 将 actor-to-rollout 权重同步放到后台执行，与后续训练和 rollout 重叠，消除 runner 每步的串行等待。系统最多保留一个进行中的同步任务，并在退出前等待最后一次同步完成，避免权重版本或资源回收不完整。

单机场景下同机权重同步本身只有 1 至 2 秒，实测端到端无可测收益。该结论已在 4 卡与 8 卡 disaggregated 两处确认——后者权重需跨 GPU 组传输，仍无可测收益。该能力面向跨机权重传输，跨机收益尚未实测。

### H20 π₀.₅ 推荐配置

**colocated 与 ManiSkill 推荐 split（actor 用 fused、rollout 用 compile），LIBERO disaggregated 推荐只开 fused。** split 是唯一同时拿到两侧收益的组合；LIBERO disaggregated 下 rollout 不在关键路径上，compile 不产生端到端收益，fused 单项反而最优。

```text
actor.model.openpi.enable_fused_prefix=true \
+rollout.model.openpi.enable_fused_prefix=false \
+rollout.enable_torch_compile=true \
+rollout.torch_compile_mode=default
```

单机 8×H20 独占节点实测（本版本代码与镜像），每组重复 2 次，`±` 为 run 间标准差：

| 场景 | baseline 稳态 step | fused | compile | split |
| --- | --- | --- | --- | --- |
| **LIBERO colocated 8 卡** | 85.07±0.28 s | −5.37% | −1.95% | **−5.87%** |
| LIBERO disaggregated 4+4 | 87.36±0.04 s | **−7.20%** | +0.02% | −5.57% |
| ManiSkill disaggregated 4+4 | 215.58±0.58 s | −4.30% | −6.63% | **−5.85%** |
| LIBERO colocated 4 卡（对比） | 75.94±0.68 s | −6.16% | −3.78% | **−6.98%** |

colocated 两个场景中 split 领先 fused 的幅度与 run 间方差相当，ManiSkill 下 split 与 compile 也在方差内持平，应理解为**「不劣于最优单项」**而非「严格更优」。split 可靠的优势在阶段指标：`time/actor_training` −5.6% 至 −7.0%，同时 `time/rollout/predict` −11.2% 至 −13.1%，两侧收益都保住了。

**收益不随卡数等比放大。** 每卡工作量不变时，4 卡到 8 卡的端到端收益仍在缩水（split 由 −6.98% 降到 −5.87%），原因还是 `no_shard` 的 all-reduce 随卡数变贵：同样的每卡工作量，baseline 的 `time/actor_training` 由 75.84 s 涨到 84.93 s（+12.0%）。rollout 侧收益受卡数影响不大（−14.0% 对 −12.4%）。扩容时应重新评估，不要按卡数外推收益。

经过验证的 LIBERO 起始配置，两组每卡工作量相同：

| | **8 卡（推荐起点）** | 4 卡 |
| --- | --- | --- |
| 训练环境数 | **128** | 64 |
| global batch / micro batch | **256** / 32 | 128 / 32 |
| horizon、`group_size`、`update_epoch` | 120、2、2 | 120、2、2 |

**4 卡取值不能直接搬到 8 卡**：actor 侧断言 `global_batch_size % (micro_batch_size × world_size) == 0`，8 卡下 `128 % 256 ≠ 0` 会在模型加载与首轮 rollout 之后才失败，global batch 必须同步放大到 256。此外 `env.eval.total_num_envs` 默认 500，8 卡下不被整除，开启评测时需改为 504。完整命令见快速上手文档。

这是 H20 上的推荐起点，不应直接视为其他 GPU 型号或任务的通用最优配置。

## 问题修复与稳定性改进

### 容器内的僵尸进程

镜像使用 `tini` 作为 PID 1，负责转发信号并回收退出的 Ray worker，修复长期运行容器中的僵尸进程残留问题。

## 使用说明

- 上述性能数字来自特定 workload 的稳态测试，环境数量、任务长度、placement 与卡数都会影响实际收益，建议在目标 workload 上复测后再决定是否启用。
- 部署、训练、面板与各场景的完整步骤见仓库根目录的 [快速上手文档](QUICKSTART.md)。
- H20 的测试方法与逐项数据见 [π₀.₅ 强化学习性能报告](docs/performance/pi05_rl_performance.md)；950PR 的同构优化见 [950PR 性能报告](docs/performance/pi05_gr00t_ascend950pr.md)；异构远程仿真的测量与配比见 [远程仿真报告](docs/performance/remote_sim_ascend950pr.md)。
