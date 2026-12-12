# π₀.₅ 强化学习性能报告

本报告给出 RLinf 三项自研性能优化在 π₀.₅ 上的实测数据：Fused Prefix Kernel、Rollout 图编译
与异步权重同步。数据测于 `0.4.0-bytedance`（基于上游 `534de60e`）。

硬件为单机 **8×H20 97GB**（独占节点）。主线场景为 8 卡，另设 4 卡对比臂以说明收益随卡数的
变化；两者每卡工作量相同，因此差异只来自并行规模本身。每个优化组重复 2 次运行，表中
`±` 为 **run 间**标准差。

面向使用者的配置建议见 [RLinf 快速上手](../../QUICKSTART.md) 第二部分第 5 节。

---

## 1. 结论

1. **收益不随卡数等比放大。** 每卡工作量不变时，8 卡的端到端收益小于 4 卡：split
   在 8 卡为 −5.87%、4 卡为 −6.98%，fused 为 −5.37% 与 −6.16%。根因是 `no_shard` 的 all-reduce 随
   卡数变贵——同样的每卡工作量，baseline 的 `time/actor_training` 从 75.84 s 涨到 84.93 s（**+12.0%**）。
2. **rollout 侧收益受卡数影响不大，actor 侧收益随卡数缩水。** compile 的 `rollout/predict` 收益
   在 4 卡与 8 卡分别为 −14.04% 与 −12.39%；fused 的 `actor_training` 收益从 −6.19% 降到 −5.37%。
3. **colocated 与 ManiSkill 的推荐是 split（actor 用 fused、rollout 用 compile），LIBERO
   disaggregated 的推荐是只开 fused。** split 是唯一同时拿到两侧阶段收益的配置，在 colocated
   两个场景点估计最优、ManiSkill 下与 compile 在方差内持平；LIBERO disaggregated 的瓶颈在
   actor（见第 3 节），compile 没有端到端收益（+0.02%），fused 单项（−7.20%）显著优于
   split（−5.57%）。
4. **fused 的显存收益仅限前向。** 一旦梯度真正流经融合层（可训练 prefix），显存不降反升，
   在 95 GB 卡上任何 micro batch 都放不下，而未融合实现 81 GB 即可运行。见 4.6。
5. **异步权重同步在单机无可测收益**，4 卡与 8 卡 disaggregated 两处确认；目标场景是跨机权重传输。

### 推荐配置

| 场景 | 推荐 | 端到端收益 |
|---|---|---|
| **colocated（4 卡或 8 卡）** | **split** | 4 卡 −6.98%，8 卡 −5.87% |
| **ManiSkill disaggregated** | **split**（或只开 compile，二者不可分辨） | 4+4：split −5.85%、compile −6.63% |
| **LIBERO disaggregated** | **只开 fused** | 4+4：fused −7.20%（split −5.57%，compile +0.02%） |
| 任何场景 | ❌ 不要把 fused 与 compile 同时落在 rollout 上（见 4.3） | |

split 的完整写法：

```text
actor.model.openpi.enable_fused_prefix=true \
+rollout.model.openpi.enable_fused_prefix=false \
+rollout.enable_torch_compile=true \
+rollout.torch_compile_mode=default
```

---

## 2. 测试方法

### 2.1 环境

| 项 | 取值 |
|---|---|
| 硬件 | 单节点 8×H20 97GB，独占节点 |
| 模型 | π₀.₅（openpi），LIBERO SFT / ManiSkill SFT 检查点 |
| 训练模式 | async PPO（`train_async.py`） |
| 基线配置 | `examples/embodiment/config/` 下的对应 example config，仅修改 placement 与 `experiment_name`；工作量与开关全部走 CLI override |
| 图编译模式 | `torch_compile_mode=default`（代码兜底值 `max-autotune-no-cudagraphs` 编译开销显著更高，未采用） |

### 2.2 场景矩阵

| 编号 | 环境 | placement | 工作量 | 重复 |
|---|---|---|---|---|
| a1 | LIBERO | colocated 8 卡 | envs 128 / horizon 120 / gbs 256 / micro 32 | 2 |
| a4 | LIBERO | colocated 4 卡（**对比臂**） | envs 64 / horizon 120 / gbs 128 / micro 32 | 2 |
| a2 | LIBERO | disaggregated 4+4 | 同 a1 | 2 |
| a3 | ManiSkill | disaggregated 4+4 | envs 320 / gbs 5120 / micro 32（出厂配置） | 2 |
| b2 | LIBERO | disaggregated 4+4，**可训练 prefix** | micro 4，`train_expert_only=false` | 1 |

a1 与 a4 采用弱扩展：每卡 per-rank batch 均为 32、每卡 16 个 env，因此每卡工作量完全一致，
4→8 的差异只来自并行规模本身。

### 2.3 优化组定义

| 组 | actor fused | rollout fused | rollout compile | 异步权重同步 |
|---|---|---|---|---|
| `baseline` | 关 | 关 | 关 | 开 |
| `fused` | 开 | 开 | 关 | 开 |
| `compile` | 关 | 关 | 开 | 开 |
| `split` | 开 | **关** | 开 | 开 |
| `nomixin`（仅 a2） | 关 | 关 | 关 | **关** |

`fused` 组中 rollout 侧同时开启 fused，是因为 rollout 的模型配置由 actor 深拷贝而来；`split`
组使用 `+rollout.model.openpi.enable_fused_prefix=false` 单独关闭 rollout 侧。

### 2.4 取数口径

- 数据源为 TensorBoard event 文件。`metrics.log` 是 rich 渲染的表格，数值会被截断，不可用于取数。
- 稳态窗口：每个 run 的最后 8 步。
- **每个 run 先归约为一个稳态均值，再跨 run 统计**；表中 `±` 为 **run 间**标准差。
- 95% 区间按 Welch 差值计算，自由度取 `(n_a−1)+(n_b−1)`：n=2 时 t=4.303。
- 每次 run 结束后断言开关真实生效（融合层替换日志的出现与否须与该组预期一致），不满足即判失败重跑。

---

## 3. 瓶颈侧

async PPO 下各阶段重叠执行，稳态 `time/step` 与哪个阶段的耗时贴合，瓶颈就在哪一侧
（baseline 组，单位秒）：

| 场景 | step | actor_training | env/run_interact_once | 瓶颈侧 |
|---|---|---|---|---|
| a1 LIBERO colocated 8 卡 | 85.07 | 84.93 | 86.07 | actor |
| a4 LIBERO colocated 4 卡 | 75.94 | 75.84 | 77.21 | actor |
| a2 LIBERO disagg 4+4 | 87.36 | 87.22 | 88.55 | actor |
| a3 ManiSkill disagg 4+4 | 215.58 | 158.29 | 211.19 | env / rollout |

LIBERO 三个场景的 step 都被 actor 侧卡住；ManiSkill 的 step 与环境交互耗时贴合，比 actor
侧多出约 57 s。a2 的 actor 瓶颈由 compile 组佐证：`rollout/predict` 下降 10.92% 而端到端
+0.02%，加速非瓶颈侧没有换来 step 收益。

> colocated 下加速非瓶颈侧仍有小的端到端收益（a1 compile −1.95%），因为 actor 与 rollout
> 共卡，rollout 变快会减少对 actor 的算力干扰；disaggregated 下两侧物理隔离，这条通路不存在。

---

## 4. 实测数据

### 4.1 Fused Prefix Kernel（actor 侧）

`time/actor_training`，单位秒，`±` 为 run 间标准差：

| 场景 | baseline | fused | Δ | split | Δ |
|---|---|---|---|---|---|
| a1 colocated 8 卡 | 84.93±0.27 | 80.37±0.22 | **−5.37%** | 79.94±0.15 | −5.87% |
| a4 colocated 4 卡 | 75.84±0.67 | 71.14±0.20 | **−6.19%** | 70.53±0.22 | −7.00% |
| a2 disagg 4+4 | 87.22±0.03 | 80.86±0.20 | **−7.28%** | 82.35±0.09 | −5.57% |
| a3 ManiSkill disagg 4+4 | 158.29±0.61 | 149.52±0.34 | **−5.54%** | 149.12±0.33 | −5.79% |

四个场景一致为负，落在 **−5.37%～−7.28%**，全部 95% 区间不跨零。disaggregated 两个场景中
图编译对 actor 无影响（+0.03%、−0.48%）；colocated 下 compile 组的 actor 耗时也会下降
（−1.95%、−3.81%），这是共卡带来的干扰减少，不是编译作用于 actor。

### 4.2 Rollout 图编译（rollout 侧）

`time/rollout/predict`，单位秒：

| 场景 | baseline | compile | Δ | split | Δ |
|---|---|---|---|---|---|
| a1 colocated 8 卡 | 46.15±0.67 | 40.43±0.47 | **−12.39%** | 40.09±0.14 | −13.13% |
| a4 colocated 4 卡 | 49.15±0.70 | 42.25±0.88 | **−14.04%** | 42.85±0.23 | −12.81% |
| a2 disagg 4+4 | 51.16±0.54 | 45.58±0.37 | **−10.92%** | 44.78±0.36 | −12.48% |
| a3 ManiSkill disagg 4+4 | 141.06±0.93 | 125.53±0.18 | **−11.01%** | 125.26±0.43 | −11.20% |

收益稳定在 **−10.92%～−14.04%**，受卡数影响不大（4 卡 −14.04% vs 8 卡 −12.39%）。
`split` 拿到的 rollout 收益与 `compile` 单开等同或更好。`fused` 组的 rollout 侧融合层也能
降低推理耗时（−5.34%～−8.70%），但不如 compile，且二者不能同时作用于 rollout（4.3）。

### 4.3 fused 与 compile 不能同时作用于 rollout

4 卡实测。二者直接叠加时 rollout 推理收益从约 −12% 塌陷到 −0.04%～−1.99%，三个场景一致
复现；把 fused 从 rollout 摘除后收益立即恢复。原因是融合层由自定义 `autograd.Function`
包裹，torch.compile 无法追踪，被编译的 `paligemma.model.language_model.forward` 图被打断。

正确用法即 `split`：**actor 用 fused、rollout 用 compile**。

### 4.4 端到端

`time/step`，`±` 为 run 间标准差：

| 场景 | baseline | fused | compile | split |
|---|---|---|---|---|
| a1 colocated 8 卡 | 85.07±0.28 | 80.51±0.22（−5.37%） | 83.41±0.53（−1.95%） | **80.08±0.16（−5.87%）** |
| a4 colocated 4 卡 | 75.94±0.68 | 71.26±0.21（−6.16%） | 73.07±0.09（−3.78%） | **70.64±0.22（−6.98%）** |
| a2 disagg 4+4 | 87.36±0.04 | **81.07±0.16（−7.20%）** | 87.38±0.14（+0.02%） | 82.50±0.08（−5.57%） |
| a3 ManiSkill disagg 4+4 | 215.58±0.58 | 206.31±0.28（−4.30%） | **201.29±0.72（−6.63%）** | 202.96±1.31（−5.85%） |

**如何读这张表。** colocated 两个场景中 split 点估计最优，领先 fused 的幅度（0.4～0.6 s）与
run 间方差相当；ManiSkill 下 compile 与 split 的差距（1.67 s）小于二者标准差之和，统计上
不可分辨。这三个场景用 split 即可。a2 是唯一例外：fused 领先 split 1.43 s，远超二者标准差
之和（0.24 s），差距真实。该场景瓶颈在 actor（第 3 节），compile 没有收益，而 split 组的
actor 耗时反而比 fused 组高 1.5 s（82.35 vs 80.86，见 4.1）——rollout 侧从融合换成编译后，
disaggregated 的 actor 侧略有变慢，机制未定位；净效果是该场景只开 fused 最好。

### 4.5 异步权重同步

`nomixin` 组（关闭该特性，仅 a2，测于 4 卡）：`time/actor_training` −0.83%（区间不跨零，
即**关闭后反而略快**），`rollout/predict` +0.04%（跨零），端到端差异埋在噪声里。

单机同节点内权重同步本身仅 1～2 s，无可隐藏的开销。4 卡与 **8 卡 disaggregated**（权重需跨
GPU 组传输）两处均无可测收益。该特性的目标场景是**跨机**权重传输，本报告硬件条件下未覆盖。

### 4.6 Fused Prefix Kernel 在可训练 prefix 下不可用

4.1 的全部 fused 数据均在 `train_expert_only: true` 下测得，此时 `freeze_vlm()` 使融合层只执行
前向。b2 场景专门检验可训练 prefix（梯度流经融合层）：

| 配置 | micro batch | 结果 | 进程峰值显存 |
|---|---|---|---|
| baseline（未融合） | 4 | ✅ 运行，301.7 s/step | 81 GiB |
| **fused** | 8 | ❌ OOM | 95.29 GiB |
| **fused** | 4 | ❌ OOM | 95.29 GiB |
| **fused** | 1 | ❌ OOM | 94.11 GiB |

两点结论：

1. **手写 backward 确实会被执行**，日志出现 `[fused-prefix] backward IS used`，并完成 18 层替换。
2. **融合层在训练 prefix 时的显存开销与 batch 无关。** micro batch 从 8 降到 1（八分之一）峰值
   几乎不动，说明开销不由激活值主导。未融合实现 81 GiB 即可运行，融合实现超出 95 GB 卡容量。

因此 **RELEASE_NOTES 中"带 mask 的前向峰值激活显存下降 15%～24%"是仅前向场景的结论**；一旦
梯度流经融合层，显存优势消失并反超。在 95 GB 卡 + 出厂 `no_shard` FSDP 设置下，fused 无法用于
可训练 prefix，因而也拿不到该场景的速度对比。

> 边界：以上结论基于 `sharding_strategy: no_shard`（每个 rank 持有完整优化器状态）。改用
> `full_shard` / `hybrid_shard` 后每 rank 显存会显著下降，fused 是否即可容纳**未测**，
> 不能据此断言该组合永远不可用。

### 4.7 数值一致性

融合层的输出只经两条路径进入模型其余部分：动作专家消费的逐层 prefix KV cache，以及 value
head 读取的 prefix 最终隐状态。两条路径与关闭 fused 的实现比较，输入取自真实 LIBERO SFT
检查点：

| 对比 | 逐层 K cache | 逐层 V cache | prefix 最终隐状态 |
|---|---|---|---|
| fused 开 vs 关 | 0.993221～0.998851 | 0.999059～1.000000 | 0.998933 |

数值为余弦相似度，仅统计非 padding 的真实 token。K 上的差异来自 RoPE：融合内核在 kernel 内
以 fp32 计算 cos/sin，未融合实现先转 bf16。

学习行为哨兵与之一致：各场景中 `env/success_once` 各组之间无系统性差异。

### 4.8 冷启动开销

| 项 | 实测 |
|---|---|
| compile 首步额外开销 | +53.1～+59.3 s |
| disaggregated 场景回本步数 | 约 8～12 步 |

torch.compile 产物缓存于 `/tmp/torchinductor_root` 且**跨进程持久**。同一机器上重复运行图与
shape 相同的配置时，后续 run 的首步开销会被大幅低估。比较冷启动成本前需清空该目录。

---

## 5. 指标可信度

| 类别 | 指标 | 等工作量依据 | run 间标准差 |
|---|---|---|---|
| **阶段指标** | `time/actor_training`、`time/rollout/predict` | actor 每步固定消费 1 个 store 条目；rollout 每 epoch 固定 env×horizon | ±0.03～0.93 s |
| **端到端** | `time/step` | 不适用 | ±0.04～1.31 s |

端到端的 run 间方差按场景有差别，但都足以分辨组间差异：

| 场景 | 端到端 run 间标准差 |
|---|---|
| a2 disagg 4+4 | ±0.04～0.16 |
| a4 colocated 4 卡 | ±0.09～0.68 |
| a1 colocated 8 卡 | ±0.16～0.53 |
| a3 ManiSkill disagg 4+4 | ±0.28～1.31 |

**ManiSkill + colocated 不可用于性能测量**（4 卡实测）：GPU simulator 与 actor/rollout 争抢
同卡，`rollout/generate_one_epoch` 的 step 间标准差达 ±15.6～31.3 s，同环境 disaggregated 下
仅 ±0.85 s。
