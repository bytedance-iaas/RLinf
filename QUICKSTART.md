# RLinf 快速上手

本文介绍如何在火山引擎上部署 RLinf，并跑通一次完整的具身强化学习训练。第一、二部分在
容器服务上部署并训练，主线是单机 8 卡 H20 的 π₀.₅ LIBERO async PPO，另给出 GR00T N1.7、
ManiSkill 与 SO101 的跑法；第三部分在昇腾 950PR 上训练；第四部分把仿真卸载到 NVIDIA
仿真卡上做异构训练。

内容分为两部分：**部署**只做一次，**运行训练**每次实验重复。源码、模型、日志与
checkpoint 都保存在 `/workspace` 持久卷中，Pod 重建后不会丢失。

文中 `<...>` 形式的均为占位符，执行前需替换为实际值。命令默认作用于当前 KubeConfig 指向的
集群，执行前可用 `kubectl config current-context` 核对。

开始之前需要准备一个可用的 Kubernetes 命名空间和相应的 GPU 配额。后续命令统一用 `${NS}`
指代该命名空间：

```bash
export NS=<你的命名空间>
```

---

# 一、部署

部署通过 Helm Chart 完成。Chart 创建一个 StatefulSet，其中包含两个容器：

| 容器 | 职责 |
|---|---|
| `rlinf` | 训练容器。常驻运行，进入容器后手动启动训练任务 |
| `dashboard` | 可视化面板 Sidecar。以只读方式挂载 `/workspace`，扫描日志目录并提供 Web 界面 |

面板做成 Sidecar 是为了隔离故障域。面板进程异常时只重启该容器，训练进程不受影响。

本文给出的 CPU、内存、GPU、存储与带宽取值都是已验证示例，不是统一的生产规格。上线前请按
数据规模、并发量、模型与可用性目标完成容量评估与压测。

## 1. 集群与节点要求

镜像内置 PyTorch 2.11.0（CUDA 13.0 构建）以及配套的 CUDA、cuDNN 用户态库，因此 **GPU 节点
的 NVIDIA 驱动必须支持 CUDA 13 容器**，当前验证环境使用 `580.105.08`。驱动版本过低时容器
能够启动，但训练进程无法初始化 CUDA。

按火山引擎「[创建实例时自动安装 Tesla 驱动](https://docs.volcengine.com/docs/6419/1606352?lang=zh)」
文档的方式三预装驱动、CUDA 与 cuDNN 时，可采用下面这组已验证的节点初始化参数。容器内实际
使用的 CUDA 与 cuDNN 版本仍以镜像为准：

```text
CUDA_VERSION=13.0.3
GPU_DRIVER_VERSION=580.105.08
CUDNN_VERSION=9.19.0.0
```

需要公网访问面板时，集群另有几项在创建后无法更改的前提条件，见第 4 节——如果集群尚未创建，
建议先读完那一节。

## 2. 准备面板访问凭据

Dashboard 支持 HTTP Basic 认证。通过 API 网关对外发布时必须启用认证，否则 Chart 会在渲染
阶段拒绝安装，以免把无鉴权页面挂到公网上。

Chart 只接受引用已有的 Kubernetes Secret，不支持在 values 里直接填写用户名密码。Helm 会把
values 原样保存在 release 历史中，任何能执行 `helm get values` 的人都可以读到明文。

Secret 名称没有默认值，需在 `dashboard.auth.existingSecret` 中显式指定，本文使用
`rlinf-dashboard-auth`：

```bash
kubectl create secret generic rlinf-dashboard-auth -n "${NS}" \
  --from-literal=username=<用户名> \
  --from-literal=password='<密码>'
```

Chart 默认读取 `username` 与 `password` 两个 key。Secret 若使用其他 key 名，通过
`dashboard.auth.usernameKey` 与 `dashboard.auth.passwordKey` 指定。

Secret 有命名空间属性，不能跨命名空间引用。同一份凭据要给多个命名空间使用时，需要在每个
命名空间各建一份，可以直接复制：

```bash
kubectl get secret rlinf-dashboard-auth -n <源命名空间> -o yaml \
  | sed '/namespace:/d;/resourceVersion:/d;/uid:/d;/creationTimestamp:/d' \
  | kubectl apply -n "${NS}" -f -
```

## 3. 编写 values 文件

Chart 不预设镜像版本与存储类型，以下两项必填，缺失时安装会在渲染阶段失败：

```yaml
image:
  repository: ai-containers-cn-beijing.cr.volces.com/physicalai/rlinf
  tag: <镜像版本>

persistence:
  storageClass: <集群块存储 StorageClass>    # kubectl get storageclass，例如 ebs-essd
  size: 500Gi

# 8 卡训练的实测取值。变更卡数时，按每卡约 4 core / 32Gi 申请量等比缩放
# （4 卡即 requests 16 core / 128Gi、limits 60 core / 512Gi）。
resources:
  requests: { cpu: "32", memory: 256Gi, nvidia.com/gpu: "8" }
  limits:   { cpu: "120", memory: 1Ti, nvidia.com/gpu: "8" }

dashboard:
  image:
    repository: ai-containers-cn-beijing.cr.volces.com/physicalai/rlinf-dashboard
    tag: ""            # 留空表示与 image.tag 保持一致
  auth:
    enabled: true
    existingSecret: rlinf-dashboard-auth
```

其余可选配置：

| 配置项 | 说明 |
|---|---|
| `nodeSelector` | 默认不锁定节点，由 GPU 申请量决定调度结果。需要固定到已验证的节点池时填写，例如 `node.kubernetes.io/instance-type: ecs.hpcpni3ln.45xlarge`（H20 × 8）。改用其他规格时同步调整 `resources` |
| `dashboard.logsPath` | 面板扫描的日志目录，默认 `/workspace/RLinf/logs`。须与训练时的 `log_path` 一致，否则界面中不会出现对应的 run |
| `dshmSize` | 共享内存大小，默认 `256Gi`。容器默认的 64Mi 会让多进程仿真报 Bus error |
| `persistence.size` | 持久卷容量，默认 `500Gi`。创建后不可修改，扩容需直接调整 PVC |

## 4. 配置公网入口（API 网关）

不需要公网访问时可跳过本节，保持 `apig.enabled=false`（默认值），用端口转发访问面板。

### 前提条件

接入 API 网关前需确认四项，**前两项在集群创建后无法更改**：

1. 集群网络模型为 VPC-CNI。在容器服务控制台打开集群「总览」页，「集群网络配置 > 网络模型」
   应显示 VPC-CNI。
2. 集群所在地域已上线 API 网关，参见
   「[地域和可用区](https://www.volcengine.com/docs/6569/111925)」。
3. 已开通 API 网关服务。未开通时登录 [API 网关控制台](https://console.volcengine.com/veapig)
   按向导开通。
4. 集群已安装 `apig-controller` 组件，参见
   「[安装组件](https://www.volcengine.com/docs/6460/101014)」。

集群「总览」页同时给出后面要用的两项信息：所属私有网络（VPC），以及该 VPC 下的子网。

下面两种接入方式都只需一次 helm 安装。网关也可以先在 API 网关控制台手工创建，创建完成后按
方式 A 接入；需要控制日志、监控、链路追踪这些 Chart 未暴露的网关配置时用这种做法，字段说明
见「[创建实例](https://www.volcengine.com/docs/6569/85693)」。

### 方式 A：接入已有网关

集群里已有网关，或访问地址需要长期固定、多个组件共用一个入口时，用这种方式。

```yaml
apig:
  enabled: true
  create: false
  existingId: <网关实例 ID>          # 于 API 网关控制台查询
  ingressClassName: <网关声明的 class>
  host: rlinf.apig.local            # 内部占位域名，同一网关下不可重复
```

**网关实例 ID**：登录 API 网关控制台，进入「实例管理」，实例列表「名称/ID」列中名称下方的
那串即是。网关在控制台中显示的名称通常与 Kubernetes 中的对象名称不一致，匹配时以实例 ID
为准。

**ingress class**：在控制台手工创建的网关，ingress class 就是实例名称本身。由方式 B 创建的
网关，在集群中执行下面的命令，找到 ID 与上一步一致的那行，`CLASS` 列的值即是：

```bash
kubectl get apiginstance -A -o custom-columns=\
NAME:.metadata.name,ID:.status.id,CLASS:.spec.ingress.ingressClasses
```

`helm uninstall` 不会影响以这种方式接入的网关本身。

### 方式 B：新建网关

首次部署、集群里还没有任何网关时，让 Helm 顺带建一个，后续其他组件可以复用它。

```yaml
apig:
  enabled: true
  create: true
  subnetIds:
    - <可用区 A 的子网 ID>
    - <可用区 B 的子网 ID>
  host: rlinf.apig.local
  # existingId 必须留空
  # retainOnDelete: true    # 卸载时保留网关，见下方说明
```

**子网必须属于集群所在的 VPC**，否则网关会一直停在 `Pending` 并报 `cannot be found from
VPC`。网关最多部署在两个可用区，`subnetIds` 最少填一个、最多填两个；建议填两个不同可用区的
子网以满足容灾，每个子网至少要有 2 个可用 IP。

子网 ID 可在私有网络控制台的「子网」页按集群 VPC 筛选获得，也可以直接抄集群里任一正常工作
的 LoadBalancer Service 所用的子网：

```bash
kubectl get svc -A -o jsonpath='{range .items[*]}{.metadata.annotations.service\.beta\.kubernetes\.io/volcengine-loadbalancer-subnet-id}{"\n"}{end}' | sort -u
```

一次安装即可，无需回填任何信息。网关开通需要几分钟，用以下命令观察：

```bash
kubectl get apiginstance rlinf-apig -n "${NS}"
```

状态变为 `Running` 后，实例 ID 会写入该资源的 `status.id`，Ingress 通过 ingress class 自动
完成绑定。

这个 ID 不要回填到 `apig.existingId`。`existingId` 会写入 `spec.id`，而该字段在 CRD 中不可
变，准入校验会拒绝后续每一次 `helm upgrade`：

```text
spec.id: Forbidden: forbidden to update, old: , new: <id>
```

此后 release 会一直处于 `failed`，直到把该值清空。`existingId` 仅用于方式 A。

方式 B 创建的网关默认随 `helm uninstall` 一并删除，其自动分配的 `*.volceapi.com` 域名同时
回收，重新部署将得到一个新域名。需要长期保留该地址时，把 `apig.retainOnDelete` 设为 `true`，
执行 `helm upgrade` 并确认 APIGInstance 已带上保留策略后再卸载。保留下来的网关可能继续
计费，清理前还需确认没有其他组件正在共用。

### 网关规格

`instanceSpecCode`、`clbSpecCode`、`replicas`、`publicNetworkBillingType`、
`publicNetworkBandwidth` 均为可选项，留空时由平台采用默认配置（实测为 1c2g / small_1 /
2 副本 / 200 Mbps）。这组默认值仅可作为小规模验证环境的起点，不代表所有业务负载；生产环境
请根据并发连接数、请求速率、响应大小、可用性目标与压测结果选择规格。数据集与训练数据通过
TOS、EBS 等通道传输，不经过该网关。

显式指定时注意 `publicNetworkBandwidth` 与 `replicas` 在 CRD 中是整数类型，写成带引号的
字符串会被校验拒绝。

### 关于 apig.host

`host` 是内部占位域名，不对外访问，也不需要在 DNS 中注册。APIG 用它区分路由：每个不同的
host 会获得一个独立的 `*.volceapi.com` 托管域名。两条约束：同一网关上的 host 不能重复；
不要把平台分配的 `*.volceapi.com` 域名填到这里。

RLinf 的默认值是 `<release 名>.apig.local`，本文 release 名为 `rlinf`，即 `rlinf.apig.local`。
多个组件复用同一网关时，只要 release 名不同，默认值就不会冲突。

## 5. 执行安装

```bash
helm install rlinf oci://ai-containers-cn-beijing.cr.volces.com/physicalai/rlinf \
  --version 2.0.0 \
  -n "${NS}" -f values.yaml
```

也可以在容器服务控制台的「应用中心 > Helm 应用 > 创建 Helm 应用」中完成，效果一致：Chart
来源选「第三方」，协议选 `oci://`，鉴权方式选 `None`，在参数配置中粘贴 values 内容。

命令中的 `rlinf` 是 release 名，它决定了一批资源的名称，其中包括持久卷。**定好之后不要再
改**，改名会导致新 release 重新申请一块空盘，原有数据不会自动迁移。

## 6. 验证部署结果

```bash
kubectl rollout status statefulset/rlinf -n "${NS}" --timeout=10m
kubectl get pod -n "${NS}"
```

部署成功时 Pod 状态为 `2/2 Running`，表示训练容器与面板容器均已就绪：

```text
NAME      READY   STATUS    RESTARTS   AGE
rlinf-0   2/2     Running   0          2m
```

再确认持久卷已绑定，以及训练容器识别到了预期数量的 GPU：

```bash
kubectl get pvc -n "${NS}"
kubectl exec rlinf-0 -n "${NS}" -c rlinf -- nvidia-smi -L
```

PVC 状态应为 `Bound`，`nvidia-smi -L` 列出的 GPU 数量应与 `resources` 中申请的一致。启用
API 网关时，还应确认 Ingress 已获得地址、对应 APIGInstance 的 `PHASE` 为 `Running`：

```bash
kubectl get ingress,apiginstance -n "${NS}"
```

面板容器的日志可以单独查看：

```bash
kubectl logs rlinf-0 -n "${NS}" -c dashboard
```

## 7. 访问 Dashboard

**已启用 API 网关**：平台会为每个 host 分配独立的 `*.volceapi.com` 域名。该域名无法通过
`kubectl` 查询，既不在 APIGInstance 的 `status` 里，也不在 Ingress 上，需要到 API 网关控制台
获取：进入对应实例，打开「服务列表（域名）」，「域名」列中「公网」标签后面的即是。打开该
域名后，用第 2 节创建的凭据登录。

这个域名一旦生成就不再变化，可以直接对外公布，但它依附于网关——方式 B 创建的网关被
`helm uninstall` 删除后域名一并回收，重建会得到新的。需要完全自主的地址时，可在控制台绑定
自有域名并做 CNAME 解析。

**未启用 API 网关**：使用端口转发访问。

```bash
kubectl port-forward -n "${NS}" pod/rlinf-0 8420:8420
```

随后在浏览器中打开 `http://localhost:8420`。

此时还没有训练任务，页面为空是正常的。训练启动后面板每 5 秒自动发现一次，无需重启。页面
结构与各项指标的含义见第二部分第 7 节。

---

# 二、运行训练

## 1. 进入训练容器

```bash
kubectl exec -it rlinf-0 -n "${NS}" -c rlinf -- bash
```

Pod 中有两个容器，`-c rlinf` 不能省略。后续命令都在容器内执行。

## 2. 准备 π₀.₅ 模型

镜像内置了 `oniond`，直接从对象存储拉取 SFT 检查点：

```bash
mkdir -p /workspace/models
export BUCKET=ai-infra
oniond download model RLinf-Pi05-LIBERO-SFT --dir /workspace/models
```

模型在 `ai-infra` 桶中，`BUCKET` 环境变量不能省略。

模型会落在 `/workspace/models/RLinf-Pi05-LIBERO-SFT`，训练命令中 actor 与 rollout 的
`model_path` 都指向这个路径。下载支持断点续传，中断后重跑同一条命令即可。

模型已存在时跳过本节，可以先确认一下：

```bash
test -d /workspace/models/RLinf-Pi05-LIBERO-SFT && echo "model exists"
```

## 3. 本文使用的训练配置

基础配置文件为
`examples/embodiment/config/libero_spatial_async_ppo_openpi_pi05.yaml`，并通过命令行覆盖为
经过验证的配置。以下两组取值均为实测，每卡工作量相同（per-rank batch 32、每卡 16 个 env）：

| | **8 卡（本文主线）** | 4 卡 |
|---|---|---|
| 模式 | async + colocated，actor/rollout/env 共用全部 GPU | 同左 |
| 训练环境数 | **128** | 64 |
| horizon | 120 | 120 |
| `group_size` / `update_epoch` | 2 / 2 | 2 / 2 |
| global batch / micro batch | **256** / 32 | 128 / 32 |
| checkpoint | 每 40 step 及最后一步保存 | 同左 |

> ⚠️ **4 卡的取值不能直接搬到 8 卡。** actor 侧有硬断言
> `global_batch_size % (micro_batch_size × world_size) == 0`，8 卡下 `128 % (32×8) = 128 ≠ 0`
> 会在模型加载与首轮 rollout 完成后才失败。global batch 必须同步放大到 256。
>
> 另外 `env.eval.total_num_envs` 默认 500，8 卡下 `500 % 8 ≠ 0`。性能测试关闭了 eval 所以不触发，
> 但**正常开着 eval 训练时会撞上**，需改成能被卡数整除的值（如 504）。

第 6 节的启动命令给出的是 8 卡取值；改跑 4 卡时按上表把 `env.train.total_num_envs` 换成 64、
`actor.global_batch_size` 换成 128 即可。

## 4. 性能优化特性

RLinf 在标准训练流程之外提供三项自研性能优化，默认均为关闭状态。本节说明各自的作用，
第 5 节给出按场景的推荐组合与实测收益。

| 特性 | 配置项 | 作用侧 |
|---|---|---|
| 异步权重同步 | `+actor.sync_weight_no_wait=true` | actor |
| Fused Prefix Kernel | `actor.model.openpi.enable_fused_prefix=true` | actor（默认同时作用于 rollout） |
| Rollout 图编译 | `+rollout.enable_torch_compile=true` `+rollout.torch_compile_mode=default` | rollout |

### 4.1 异步权重同步

actor 完成参数更新后无需等待权重同步至 rollout，可以立即继续下一步计算，把同步开销与训练
重叠。框架保证同一时刻只有一次同步在执行，权重不会乱序或积压。该行为适用于 async 训练：
rollout 使用落后一个版本的权重，本身就是 off-policy 训练的预期行为。

### 4.2 Fused Prefix Kernel

π₀.₅ 的 PaliGemma prefix 在 CUDA 上使用融合的前向计算与手写反向实现，保留原有参数和 checkpoint key。当前 OpenPI 的 joint-expert、suffix 和 CPU 调用沿用原始实现；prefix 的 GELU 与上游保持一致。

rollout 的模型配置由 actor 深拷贝而来，因此这个开关默认同时作用于 actor 与 rollout。需要
rollout 单独关闭时，追加 `+rollout.model.openpi.enable_fused_prefix=false`。

### 4.3 Rollout 图编译

对 rollout 推理启用 torch.compile，加速 π₀.₅ 的动作预测。首步存在一次性编译开销，实测增加
约 53 至 59 秒，不应据此判断稳态性能。

两处写法需要注意：

- `sync_weight_no_wait` 与 `rollout.enable_torch_compile` 不在 YAML 中预定义，覆盖时必须带
  `+` 前缀，否则 Hydra 会报 `Key not in struct`。
- `torch_compile_mode` 需显式写成 `default`。省略时会走代码兜底值
  `max-autotune-no-cudagraphs`，编译开销明显更高，得到的也不是第 5 节的数字。

## 5. 优化组合推荐与实测收益

**colocated 与 ManiSkill 推荐 split（actor 用 fused、rollout 用 compile）；LIBERO disaggregated
推荐只开 fused**——该场景下 rollout 不在关键路径上，compile 没有端到端收益，fused 单项最优。

```text
actor.model.openpi.enable_fused_prefix=true \
+rollout.model.openpi.enable_fused_prefix=false \
+rollout.enable_torch_compile=true \
+rollout.torch_compile_mode=default
```

单机 8×H20 独占节点、本版本代码与镜像实测，每组重复 2 次，`±` 为 run 间标准差：

| 场景 | baseline | fused | compile | split |
|---|---|---|---|---|
| **LIBERO colocated 8 卡（本文配置）** | 85.07±0.28 s | −5.37% | −1.95% | **−5.87%** |
| LIBERO disaggregated 4+4 | 87.36±0.04 s | **−7.20%** | +0.02% | −5.57% |
| ManiSkill disaggregated 4+4 | 215.58±0.58 s | −4.30% | −6.63% | **−5.85%** |
| LIBERO colocated 4 卡（对比） | 75.94±0.68 s | −6.16% | −3.78% | **−6.98%** |

> colocated 下 split 领先 fused 的幅度与 run 间方差相当，ManiSkill 下 split 与 compile 也在
> 方差内持平，因此应理解为 **"不劣于最优单项"** 而非"严格更优"。它可靠的优势在阶段指标：见下表。

各优化项的稳态收益（四个场景实测）：

| 优化项 | 观察指标 | 相对 baseline | 备注 |
|---|---|---|---|
| Fused Prefix Kernel | `time/actor_training` | **−5.4%～−7.3%** | colocated 下收益随卡数略缩水：4 卡 −6.2%、8 卡 −5.4% |
| Rollout 图编译 | `time/rollout/predict` | **−10.9%～−14.0%** | 受卡数影响不大，4 卡与 8 卡分别为 −14.0% / −12.4% |
| 异步权重同步 | — | 单机无可测收益 | 已在 4 卡与 8 卡 disaggregated 两处确认，面向跨机场景 |

**收益不随卡数等比放大。** 每卡工作量不变时，4→8 卡端到端收益仍在缩水（split −6.98% →
−5.87%）。根因是 `no_shard` 的 all-reduce 随卡数变贵：同样的每卡工作量，baseline 的
`time/actor_training` 从 75.84 s 涨到 84.93 s（+12.0%）。因此**卡更多不等于优化收益更大**，
扩容时应重新评估。

fused 与 compile **不要同时落在 rollout 上**。两者直接叠加会互相抵消，rollout 推理收益从 −12%
掉到 −0% 至 −2%——上面 split 的写法中那行
`+rollout.model.openpi.enable_fused_prefix=false` 正是用来避免这一点的。

> ⚠️ **fused 的显存收益仅限前向。** 若配置为可训练 prefix（`train_expert_only=false`），
> 梯度会流经融合层，显存不降反升：实测在 95 GB 卡上任何 micro batch（8 / 4 / 1）都放不下，
> 而未融合实现 81 GB 即可运行。该场景下请勿启用 fused。

> 完整的测试方法、逐场景数据与测量口径，见
> [π₀.₅ 强化学习性能报告](docs/performance/pi05_rl_performance.md)。

## 6. 启动训练

RLinf 提供 `examples/embodiment/run_async.sh` 作为标准入口，可自动完成环境变量设置：

```bash
bash examples/embodiment/run_async.sh libero_spatial_async_ppo_openpi_pi05 LIBERO
```

该脚本不支持追加额外的配置覆盖参数。需要调整 batch、环境数量或启用上述优化特性时，直接
调用训练脚本：

```bash
cd /workspace/RLinf
source switch_env openpi

export EMBODIED_PATH=/workspace/RLinf/examples/embodiment
export PYTHONPATH=/workspace/RLinf:${PYTHONPATH:-}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export ROBOT_PLATFORM=LIBERO

export RUN_NAME="$(date +%Y%m%d-%H%M%S)-pi05-libero-8gpu"
export LOG_DIR="/workspace/RLinf/logs/${RUN_NAME}"
mkdir -p "${LOG_DIR}"

setsid python examples/embodiment/train_async.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name libero_spatial_async_ppo_openpi_pi05 \
  runner.logger.log_path="${LOG_DIR}" \
  runner.logger.experiment_name="${RUN_NAME}" \
  +runner.run_id="${RUN_NAME}" \
  runner.val_check_interval=-1 \
  algorithm.group_size=2 \
  algorithm.update_epoch=2 \
  env.train.total_num_envs=128 \
  env.train.max_episode_steps=120 \
  env.train.max_steps_per_rollout_epoch=120 \
  actor.global_batch_size=256 \
  actor.micro_batch_size=32 \
  actor.model.model_path=/workspace/models/RLinf-Pi05-LIBERO-SFT \
  rollout.model.model_path=/workspace/models/RLinf-Pi05-LIBERO-SFT \
  +actor.sync_weight_no_wait=true \
  actor.model.openpi.enable_fused_prefix=true \
  +rollout.model.openpi.enable_fused_prefix=false \
  +rollout.enable_torch_compile=true \
  +rollout.torch_compile_mode=default \
  > "${LOG_DIR}/run.log" 2>&1 < /dev/null &
echo $! > "${LOG_DIR}/driver.pid"
```

命令末尾五行是第 4 节的**自研优化参数**，其余为常规训练配置。前四行合起来就是第 5 节推荐
的 **split**：fused 只作用于 actor、图编译只作用于 rollout，是实测五个场景中唯一同时拿到两侧
收益的组合，也是各 placement 下的安全默认，改用 disaggregated 时同样适用。

- **`actor.model.openpi.enable_fused_prefix=true`** 与
  **`+rollout.model.openpi.enable_fused_prefix=false`**，Fused Prefix Kernel（4.2）只留在
  actor 侧。第二行不能省——rollout 的模型配置由 actor 深拷贝而来，省掉它 fused 会跟着落到
  rollout 上，与图编译互相抵消；
- **`+rollout.enable_torch_compile=true`** 与 **`+rollout.torch_compile_mode=default`**，
  Rollout 图编译（4.3）。首步有 53～59 秒的一次性编译开销，只跑几步的验证性运行可以摘掉这
  两行；
- **`+actor.sync_weight_no_wait=true`**，异步权重同步（4.1）。单机没有可测收益，也没有代价，
  跨机部署时才会体现出来。

若配置为可训练 prefix（`train_expert_only=false`），删掉 fused 的那两行——见第 5 节末尾的
显存说明。

几个环境变量的用途：`EMBODIED_PATH` 是配置文件解析所必需的，缺失时 Hydra 在插值阶段就会
失败；`MUJOCO_GL` 与 `PYOPENGL_PLATFORM` 用于 LIBERO 的离屏渲染；`ROBOT_PLATFORM` 决定动作
维度与归一化方式。GPU 可见性由容器的资源申请决定，无需额外指定。

每次训练建议使用独立的 `log_path`，避免 TensorBoard 指标与面板 run 相互覆盖。`LOG_DIR` 须
位于面板扫描目录（默认 `/workspace/RLinf/logs`）之下，否则界面中不会出现该 run。

命令会依次完成 Hydra 配置解析、Ray 集群连接、actor/rollout/env worker 创建，然后开始 PPO
训练。面板会自动发现这次运行。

只想快速验证环境时，在训练命令末尾（重定向之前）追加：

```text
runner.max_epochs=2 runner.max_steps=2 runner.save_interval=-1
```

`runner.max_epochs` 与 `runner.max_steps` 需要同时设置。embodied runner 将每个 epoch 固定为
一个 RL step，只设置 `max_steps` 无法突破较小的 `max_epochs` 限制。

要把这次验证限制在一张卡上，把其余 GPU 留给正在跑的任务，再追加四行：

```text
"~cluster.component_placement" \
"+cluster.component_placement={actor: 0-0, env: 0-0, rollout: 0-0}" \
env.train.total_num_envs=16 \
actor.global_batch_size=32
```

前两行须成对出现：Hydra 的 override 语法不接受键名中的逗号，改不动配置里的
`actor,env,rollout`，只能删掉再按组件加回来。日志中出现
`hardware ranks: [[0]]` 表示已生效，`CUDA_VISIBLE_DEVICES` 对此无效。后两行取 8 卡时单张卡
的份额，不跟着缩会把八张卡的工作量压到一张卡上。

调整训练规模时不要单独修改 `env.train.total_num_envs`。actor 侧有
`total_num_envs % (global_batch_size / world_size) == 0` 的约束，只缩小环境数量会在模型加载
与首轮 rollout 完成之后才触发断言失败。控制单步耗时应通过 `max_episode_steps` 与
`max_steps_per_rollout_epoch`。

## 7. 查看训练进度

有两种查看方式，看的是同一批指标。Dashboard 读取训练进程写出的 TensorBoard 曲线与 run 元
数据，与容器内 `metrics.log` 同源同名。面板适合看趋势和横向对比，命令行适合确认进程是否在
推进。

### 7.1 Dashboard

访问方式见部署第 7 节。训练启动后面板每 5 秒自动发现一次，无需重启。

| 页面 | 内容 |
|---|---|
| 运行列表 | run 状态、健康度、训练进度与心跳。选中两个及以上可进入对比 |
| 概览 | 当前阶段、耗时、checkpoint、异常信号与核心指标 |
| 指标 | TensorBoard 曲线，按 embodied 模板分组（Task performance / Policy optimization / Off-policy lag / Value function / Rollout / Throughput / Evaluation） |
| 视频 | 训练与评测录像，`video_cfg.save_video` 打开时才有 |
| 事件 | 生命周期、阶段切换与退出原因 |
| 对比 | 多个 run 的同一指标叠加对比 |

面板右上角可切换中英文界面。核心指标为 `env/success_once`。

### 7.2 命令行

在新的 shell 中需要重新指定本次运行的目录：

```bash
export RUN_NAME=<RUN_NAME>
export LOG_DIR=/workspace/RLinf/logs/${RUN_NAME}
```

查看主日志与结构化指标：

```bash
tail -f "${LOG_DIR}/run.log"
tail -f "${LOG_DIR}/metrics.log"
```

`metrics.log` 在第一个训练 step 完成后生成。模型与 LIBERO 环境初始化期间先看 `run.log`。
只看最新进度：

```bash
grep "Global Step:" "${LOG_DIR}/metrics.log" | tail -n 5
```

本次运行的 Hydra 最终配置保存在 `${LOG_DIR}/tensorboard/config.yaml`。查看 GPU 与 Ray 状态：

```bash
nvidia-smi
ray status
```

需要注意，`metrics.log` 是 rich 渲染的表格，较长的数值会被截断，不能用于精确取数。需要精确
数值时请读 `${LOG_DIR}/tensorboard/` 下的 event 文件，或者使用面板。

### 7.3 主要指标

面板与 `metrics.log` 使用同一套指标名：

| 指标 | 含义 |
|---|---|
| `env/success_once` | 每批 episode 中至少成功一次的比例，训练效果的核心观察指标 |
| `env/return` | 环境回报 |
| `env/episode_len` | episode 长度。它逼近步数上限而 return 不涨，通常说明策略学会了拖延而不是完成任务 |
| `num_trajectories` | 每步完成的 episode 数，会有波动。它是 env 侧的产出，不是 actor 的训练 batch |
| `time/step` | 端到端每个 RL step 的耗时 |
| `time/actor_training` | actor 训练耗时 |
| `time/rollout/predict` | π₀.₅ rollout 推理耗时 |
| `time/rollout/generate_one_epoch` | rollout 生成一轮的耗时。与 `time/actor_training` 比较可判断瓶颈侧，见第 5 节 |
| `time/env/run_interact_once` | 完整 rollout/env 交互耗时 |
| `time/actor/wait_for_rollout_store_ready` | actor 等待可用轨迹的时间，用于区分 actor 慢和 actor 被饿着 |
| `rollout/discarded_unused_trajs` | 因超出 `algorithm.staleness_threshold` 被丢弃的轨迹数。持续非零说明 rollout 快于训练 |
| `train/actor/policy_loss` | policy loss |
| `train/critic/value_loss` | value loss |
| `train/critic/explained_variance` | critic 解释方差。小于等于 0 表示价值头不如直接预测均值，此时 actor 侧曲线不能按表面读 |
| `eval/success_once` | 确定性评测成功率，`runner.val_check_interval` 触发时才有 |

## 8. Checkpoint

当前配置每 40 step 及最后一个 step 保存一次。embodied runner 会在 `log_path` 下附加一层
`experiment_name`，因此完整路径为：

```text
${LOG_DIR}/${RUN_NAME}/checkpoints/global_step_<N>/actor/
```

主要内容：

```text
actor/dcp_checkpoint/                         # 模型、optimizer 与 scheduler 状态
actor/model_state_dict/full_weights.pt        # rank 0 汇总的完整模型权重
```

恢复训练时，先记录原有 checkpoint 路径：

```bash
export RESUME_DIR=/workspace/RLinf/logs/<OLD_RUN_NAME>/<OLD_RUN_NAME>/checkpoints/global_step_40
```

然后在训练命令末尾追加：

```text
runner.resume_dir="${RESUME_DIR}"
```

`runner.resume_dir` 须指向 `global_step_<N>` 目录，而不是其下的 `actor` 子目录。恢复后的
训练可以使用新的 `RUN_NAME` 与 `LOG_DIR`，`RESUME_DIR` 仍指向原有运行的绝对路径。

## 9. 变体：在 SO101 上用 ManiSkill 做 RL 训练

这是 LIBERO 之外的另一条路径：把真实 SO101（SO-ARM101）机械臂的抓取摆放工作台在 ManiSkill
中重建，并在其上对 π₀.₅ 做 PPO 微调，即 real2sim。部署、容器操作、面板与 checkpoint 流程
完全复用前文，本节只给出差异部分。

| 项 | 内容 |
|---|---|
| 环境 | ManiSkill，任务 id `SO101GrabRedCube-v1` |
| 机器人 | SO101，6 自由度，关节空间绝对位置控制（`pd_joint_pos`） |
| 动作 | 6 维 `[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]`，LeRobot 归一化电机单位 |
| 观测 | 前视与腕部两路 640×480 相机，外加 6 维关节位置 |
| 成功判据 | 红色方块被放入托盘，且机械臂回到初始位（5 个手臂关节平均偏差小于 0.08 rad） |
| 配置 | `examples/embodiment/config/so101_ppo_openpi_pi05.yaml`，同步 PPO，单机 4 至 8 卡，actor/rollout/env 共卡 |

工作台几何、相机内参、初始位姿与容差都由实测的真实回合与录制的 LeRobot 数据集导出。任务
原理与单位标定细节见
[SO101 示例文档](docs/source-zh/rst_source/examples/embodied/so101_maniskill.rst)。

### 9.1 准备

镜像中已包含 ManiSkill 与 openpi 环境，容器内 `source switch_env openpi` 即可。自建环境用
`bash requirements/install.sh embodied --model openpi --env maniskill_libero`。运行时若提示
缺少 ManiSkill 资产，在容器内执行 `download_assets --assets maniskill`，默认写入
`~/.maniskill`。

还需要两样东西：SO101 的 π₀.₅ SFT 检查点，以及该检查点训练时所用的 `norm_stats.json`。强化
学习的起点必须是在仿真中已具备非零成功率的策略，PPO 放大成功，但不会凭空发现成功。

如果手上的检查点是用 LeRobot 微调的（HuggingFace 上公开的 π₀.₅ 检查点大多如此），需要先转换，
否则会静默失败——键名带 `model.` 前缀，而加载走 `strict=False`，会在不报错的情况下丢弃全部
权重，策略实际跑在随机初始化上：

```bash
python -m rlinf.utils.ckpt_convertor.openpi.convert --mode lerobot_to_openpi_pytorch \
    --input-model      /path/to/lerobot_ckpt \
    --input-norm-stats /path/to/lerobot_ckpt/policy_preprocessor_step_3_normalizer_processor.safetensors \
    --output-model     /workspace/models/so101_sft_openpi_pi05 \
    --asset-id         my-dataset
```

`--asset-id` 决定 `norm_stats.json` 的落点（`<output-model>/<asset-id>/norm_stats.json`），
要与 9.2 节 `SO101_NORM_STATS` 指向的路径一致；输出目录同理对应 `SO101_CKPT`。其余模式与用法见
[检查点转换器说明](rlinf/utils/ckpt_convertor/openpi/README.md)。

仿真侧冒烟检查不需要检查点：

```bash
python -m toolkits.so101_smoke
```

### 9.2 启动训练

```bash
cd /workspace/RLinf
source switch_env openpi

export EMBODIED_PATH=/workspace/RLinf/examples/embodiment
export PYTHONPATH=/workspace/RLinf:${PYTHONPATH:-}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

export SO101_CKPT=/workspace/models/so101_sft_openpi_pi05
export SO101_NORM_STATS=/workspace/assets/so101/norm_stats.json

export RUN_NAME="$(date +%Y%m%d-%H%M%S)-pi05-so101"
export LOG_DIR="/workspace/RLinf/logs/${RUN_NAME}"
mkdir -p "${LOG_DIR}"

setsid python examples/embodiment/train_embodied_agent.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name so101_ppo_openpi_pi05 \
  runner.logger.log_path="${LOG_DIR}" \
  runner.logger.experiment_name="${RUN_NAME}" \
  +runner.run_id="${RUN_NAME}" \
  actor.model.model_path="${SO101_CKPT}" \
  rollout.model.model_path="${SO101_CKPT}" \
  actor.model.openpi_data.norm_stats_path="${SO101_NORM_STATS}" \
  > "${LOG_DIR}/run.log" 2>&1 < /dev/null &
echo $! > "${LOG_DIR}/driver.pid"
```

该任务使用同步 PPO 入口 `train_embodied_agent.py`，LIBERO 一节用的是 async 入口
`train_async.py`。`LOG_DIR` 同样须位于面板扫描目录之下，面板会自动发现这次运行。

投入长训练之前，建议先用冻结策略在带噪 rollout 分布下探针一轮，要求 `env/success_once`
不低于 5%：

```bash
python examples/embodiment/train_embodied_agent.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name so101_ppo_openpi_pi05 \
  runner.max_epochs=1 runner.val_check_interval=1 \
  actor.optim.lr=1e-9 actor.optim.value_lr=1e-9 \
  actor.model.model_path="${SO101_CKPT}" \
  rollout.model.model_path="${SO101_CKPT}" \
  actor.model.openpi_data.norm_stats_path="${SO101_NORM_STATS}"
```

评测使用同目录下的 `so101_eval_openpi_pi05`（`runner.only_eval: True`），同样通过命令行覆盖
路径，把 `model_path` 指向要评测的检查点：

```bash
python examples/embodiment/train_embodied_agent.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name so101_eval_openpi_pi05 \
  actor.model.model_path="${SO101_CKPT}" \
  rollout.model.model_path="${SO101_CKPT}" \
  actor.model.openpi_data.norm_stats_path="${SO101_NORM_STATS}"
```

`eval/success_once`（确定性）与 `env/success_once`（带噪 rollout）应分开报告，两者可以相差
十几个百分点。

配置中有三项刻意偏离 π-RL 默认配方，默认值在本任务上已知会崩塌，请不要还原：
`actor.model.num_action_chunks: 10`（须等于检查点的 action horizon）、
`actor.model.openpi.noise_logvar_range: [0.02, 0.04]`、`actor.global_batch_size: 4096`
（等于每轮样本数，即每轮恰好一次更新）。

第 4 节的优化开关同样适用于该任务，同为 openpi π₀.₅。不过第 5 节的数据是在 LIBERO 与
ManiSkill 的 async 场景下测得的，SO101 上未做测量。

### 9.3 导出到真机

训练产物要在真机上跑，需要走回 LeRobot：它的异步推理栈通过
`policy_class.from_pretrained()` 加载策略，只认 LeRobot 布局。导出之后机器人侧可以直接用
现成的 `robot_client`（动作队列、提前重取、chunk 重叠聚合），不必自己写控制循环。这是 9.1
那次转换的反方向。`--ckpt` 指向按评测结果选定的 `global_step_<N>` 目录，即包含 `actor/` 的
那一层：

```bash
python -m rlinf.utils.ckpt_convertor.openpi.convert --mode sft_to_lerobot \
    --ckpt       "${LOG_DIR}/${RUN_NAME}/checkpoints/global_step_30" \
    --template   /path/to/lerobot_pi05_same_robot \
    --norm-stats "${SO101_NORM_STATS}" \
    --chunk-size 10 \
    --num-steps  4 \
    --output     /workspace/models/so101_rl_lerobot
```

`--template` 是**同一台机器人**的 LeRobot pi05 检查点，它提供 `config.json` 与 processor
JSON 并定义目标键集，因此其特征名与维度必须与 `robot_client` 实际发送的一致；9.1 里作为
转换输入的那份 LeRobot 检查点正好可以充当模板。`--norm-stats` 用 SFT、RL 与评测一路用下来
的同一份统计量——模板自带的来自它自己的数据集，必须覆盖。

`--chunk-size` 与 `--num-steps` 的默认值（10 和 4）就是本任务的正确取值，但两者都不能想当然
地沿用模板：chunk 长度须等于策略微调时的 horizon，向一个按 10 训练的策略要 50 个动作，多出
来的 40 个从来没有过训练目标；去噪步数决定推理时 ODE 的积分步数，同样的权重和输入在不同步数
下给出不同动作，沿用 LeRobot 默认的 10 而不是 RLinf 的 4，实测每个关节的误差都要差约 26%。

转换器会拿转换后的键集与模板核对，任何缺失、多余或形状不符的键都会让它拒绝写出，因此不会有
被静默截断的产物流到机器人上。但要注意，**往返一致不等于导出正确**：两个方向都验证过无损，
这只能说明两个映射互为逆运算，如果 openpi 与 LeRobot 的分位数归一化约定存在差异，这种差异
会在一次往返中相互抵消，却仍然在真机上是错的。上硬件之前，先用导出结果复跑一次离线评测，
确认它能复现源检查点的成绩。


## 10. 变体：用 GR00T N1.7 训练 LIBERO

与主线的区别是模型与配置：GR00T N1.7 用同步 PPO 入口 `train_embodied_agent.py` 和 `gr00t_n1d7` 虚拟环境，没有 π₀.₅ 那组优化开关。

下载 backbone 与 LIBERO 检查点：

```bash
export BUCKET=ai-infra
oniond download model Cosmos-Reason2-2B --dir /workspace/models
oniond download model GR00T-N1.7-LIBERO --include 'libero_spatial/*' \
  --exclude 'libero_spatial/global_step*' --dir /workspace/models
```

批量形状按每卡 4 个 env、每卡 batch 16 / micro 2 缩放，8 卡即 `env.train.total_num_envs=32`、`actor.global_batch_size=128`（配置默认值是 2 卡形状）：

```bash
cd /workspace/RLinf
source switch_env gr00t_n1d7

export EMBODIED_PATH=/workspace/RLinf/examples/embodiment
export PYTHONPATH=/workspace/RLinf:${PYTHONPATH:-}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export ROBOT_PLATFORM=LIBERO

export RUN_NAME="$(date +%Y%m%d-%H%M%S)-gr00t-libero"
export LOG_DIR="/workspace/RLinf/logs/${RUN_NAME}"
mkdir -p "${LOG_DIR}"

setsid python examples/embodiment/train_embodied_agent.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name libero_spatial_ppo_gr00t_n1d7 \
  runner.logger.log_path="${LOG_DIR}" \
  runner.logger.experiment_name="${RUN_NAME}" \
  +runner.run_id="${RUN_NAME}" \
  env.train.total_num_envs=32 \
  actor.global_batch_size=128 \
  actor.model.model_path=/workspace/models/GR00T-N1.7-LIBERO/libero_spatial \
  actor.model.backbone_model_path=/workspace/models/Cosmos-Reason2-2B \
  rollout.model.backbone_model_path=/workspace/models/Cosmos-Reason2-2B \
  > "${LOG_DIR}/run.log" 2>&1 < /dev/null &
echo $! > "${LOG_DIR}/driver.pid"
```

查看进度、checkpoint 与面板的用法与主线相同。

## 11. 变体：用 ManiSkill 训练 π₀.₅

ManiSkill 的物理与渲染都在 GPU 上。需要对应的 SFT 检查点和任务资产，资产下载后拷入源码树：

```bash
export BUCKET=ai-infra
oniond download model RLinf-Pi05-ManiSkill-25Main-SFT --dir /workspace/models
oniond download dataset maniskill_assets --dir /workspace/assets
cp -r /workspace/assets/maniskill_assets/carrot \
      /workspace/assets/maniskill_assets/partnet_mobility \
      /workspace/RLinf/rlinf/envs/sim/maniskill/assets/
```

配置默认值就是 8 卡形状（320 个 env、global batch 5120）；改卡数按每卡 40 个 env、每卡 batch 640 缩放。π₀.₅ 的优化开关同样适用：

```bash
cd /workspace/RLinf
source switch_env openpi

export EMBODIED_PATH=/workspace/RLinf/examples/embodiment
export PYTHONPATH=/workspace/RLinf:${PYTHONPATH:-}
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export ROBOT_PLATFORM=maniskill

export RUN_NAME="$(date +%Y%m%d-%H%M%S)-pi05-maniskill"
export LOG_DIR="/workspace/RLinf/logs/${RUN_NAME}"
mkdir -p "${LOG_DIR}"

setsid python examples/embodiment/train_embodied_agent.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name maniskill_ppo_openpi_pi05 \
  runner.logger.log_path="${LOG_DIR}" \
  runner.logger.experiment_name="${RUN_NAME}" \
  +runner.run_id="${RUN_NAME}" \
  actor.model.model_path=/workspace/models/RLinf-Pi05-ManiSkill-25Main-SFT \
  rollout.model.model_path=/workspace/models/RLinf-Pi05-ManiSkill-25Main-SFT \
  actor.model.openpi.enable_fused_prefix=true \
  +rollout.model.openpi.enable_fused_prefix=false \
  +rollout.enable_torch_compile=true +rollout.torch_compile_mode=default \
  > "${LOG_DIR}/run.log" 2>&1 < /dev/null &
echo $! > "${LOG_DIR}/driver.pid"
```

---

# 三、在昇腾 950PR 上运行训练

950PR 上的训练不走 Kubernetes，直接在宿主机上用 Docker 拉起 `rlinf-npu` 镜像。前提：昇腾驱动已安装（`npu-smi info` 能列出 NPU）、Docker 可用。

## 1. 启动容器

```bash
export IMG=ai-containers-cn-beijing.cr.volces.com/physicalai/rlinf-npu:<镜像版本>
docker pull "${IMG}"

docker run -d --name rlinf --privileged --net=host --shm-size 256g \
  -v /data/models:/workspace/dataset:ro \
  -v /data/rlinf-logs:/rlinf-logs \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  "${IMG}" sleep infinity

docker exec -it rlinf bash
```

镜像自带 `/root/RLinf` 源码和各模型的虚拟环境（`/opt/venv`，用 `switch_env` 切换）。`/data/models` 是宿主机上的模型目录，挂载到容器内配置所引用的 `/workspace/dataset`。进入容器后先确认 `npu-smi info` 能列出 NPU。

## 2. 准备模型与资产

在宿主机（或容器内）用 oniond 下载，落到上面挂载的模型目录：

```bash
export BUCKET=ai-infra
oniond download model RLinf-Pi05-LIBERO-SFT --dir /data/models
oniond download model RLinf-Pi05-ManiSkill-25Main-SFT --dir /data/models
oniond download model Cosmos-Reason2-2B --dir /data/models
oniond download model GR00T-N1.7-LIBERO --include 'libero_spatial/*' \
  --exclude 'libero_spatial/global_step*' --dir /data/models
oniond download dataset maniskill_assets --dir /data/assets
```

ManiSkill 的任务资产要拷进容器内的源码树：

```bash
docker exec rlinf mkdir -p /root/RLinf/rlinf/envs/sim/maniskill/assets
docker cp /data/assets/maniskill_assets/carrot rlinf:/root/RLinf/rlinf/envs/sim/maniskill/assets/
docker cp /data/assets/maniskill_assets/partnet_mobility rlinf:/root/RLinf/rlinf/envs/sim/maniskill/assets/
```

## 3. 运行推荐配置

三个场景的推荐配置以配置文件的形式随仓库提供，昇腾侧优化（融合 attention / RMSNorm / RoPE、`skip_masked_images`、`skip_reset_renders`，GR00T 的关 offload 与 `shard_grad_op`）都已内置：

| 场景 | 配置 | 虚拟环境 |
|---|---|---|
| π₀.₅ × LIBERO | `libero_spatial_ppo_openpi_pi05_ascend` | `openpi` |
| GR00T N1.7 × LIBERO | `libero_spatial_ppo_gr00t_n1d7_ascend` | `gr00t_n1d7` |
| π₀.₅ × ManiSkill | `maniskill_ppo_openpi_pi05_ascend` | `openpi` |

950PR 没有图形栈，渲染后端用 `osmesa`。在容器内启动（以 π₀.₅ × LIBERO 为例）：

```bash
cd /root/RLinf
source switch_env openpi
unset PYTHONPATH
export REPO_PATH=/root/RLinf
export ROBOT_PLATFORM=LIBERO    # ManiSkill 场景不设置
export HF_HUB_OFFLINE=1

bash tests/e2e_tests/embodied/run.sh libero_spatial_ppo_openpi_pi05_ascend osmesa \
  runner.max_epochs=<步数> \
  runner.logger.log_path=/rlinf-logs/<run 名>
ray stop
```

配置默认把三个组件共置在卡 0–1。扩到 8 卡时按每卡 8 个 env、每卡 batch 64 放大，并把 horizon 恢复为完整的 240 步：

```text
"~cluster.component_placement" \
"+cluster.component_placement={actor: 0-7, env: 0-7, rollout: 0-7}" \
env.train.total_num_envs=64 \
env.train.max_episode_steps=240 \
env.train.max_steps_per_rollout_epoch=240 \
actor.global_batch_size=512 \
actor.micro_batch_size=16
```

## 4. async PPO

async 入口在 950PR 上同样可用，配置与第二部分第 6 节相同，渲染后端换成 `osmesa`、昇腾融合算子用覆盖打开。4 卡的参考命令：

```bash
cd /root/RLinf
source switch_env openpi
export EMBODIED_PATH=/root/RLinf/examples/embodiment
export PYTHONPATH=/root/RLinf
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export ROBOT_PLATFORM=LIBERO HF_HUB_OFFLINE=1

python examples/embodiment/train_async.py \
  --config-path "${EMBODIED_PATH}/config" \
  --config-name libero_spatial_async_ppo_openpi_pi05 \
  "~cluster.component_placement" \
  "+cluster.component_placement={actor: 0-3, env: 0-3, rollout: 0-3}" \
  runner.logger.log_path=/rlinf-logs/<run 名> \
  runner.logger.experiment_name=<run 名> \
  runner.val_check_interval=-1 runner.save_interval=-1 \
  env.train.total_num_envs=64 \
  env.train.max_episode_steps=120 env.train.max_steps_per_rollout_epoch=120 \
  algorithm.group_size=2 algorithm.update_epoch=2 \
  actor.global_batch_size=128 actor.micro_batch_size=32 \
  actor.model.model_path=/workspace/dataset/RLinf-Pi05-LIBERO-SFT \
  rollout.model.model_path=/workspace/dataset/RLinf-Pi05-LIBERO-SFT \
  actor.model.openpi.npu_fused_attention=true \
  actor.model.openpi.npu_fused_rms_norm=true \
  actor.model.openpi.npu_fused_rope=true \
  ++env.train.skip_reset_renders=true
```

---

# 四、异构：把仿真卸载到 NVIDIA 仿真卡

训练卡不一定擅长仿真：950PR 没有图形栈，H20 的图形单元很少。远程仿真层通过 HeteroPulse 库把仿真工作卸载到一台带 NVIDIA 卡的机器上，按仿真器分两种切法：

| 切法 | 适用 | 训练机上跑什么 | 仿真机上跑什么 | 训练侧配置 |
|---|---|---|---|---|
| 渲染远程 | LIBERO 等 MuJoCo 系 | 物理、观测、reset | 只做渲染 | `++env.train.remote_render.address=<ip>:18990` |
| 整 env 远程 | ManiSkill（物理要 GPU） | env worker 只转发 | 整个仿真器 | `++env.train.remote.address=<ip>:18991` |

训练机与仿真机都需要 HeteroPulse（0.2.0 起，本版本镜像的各具身 venv 已预装）。详细机制、网络与规格建议见仓库文档的 remote_render 与 remote_env 两篇指南。

## 1. 在集群里拉起仿真卡 Pod（H20 场景）

训练在 H20 Pod 里、仿真卡也在同一集群时，用一个单卡 Pod 做仿真服务。把 `nodeSelector` 指向仿真卡节点：

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: rlinf-sim
  namespace: rlinf
  labels: { app: rlinf-sim }
spec:
  restartPolicy: Always
  nodeSelector:
    kubernetes.io/hostname: <仿真卡节点>
  containers:
    - name: sim
      image: ai-containers-cn-beijing.cr.volces.com/physicalai/rlinf:<镜像版本>
      args: ["sleep", "infinity"]
      env:
        - { name: NVIDIA_DRIVER_CAPABILITIES, value: all }
      resources:
        requests: { cpu: "8", memory: 32Gi, nvidia.com/gpu: "1" }
        limits:   { cpu: "28", memory: 64Gi, nvidia.com/gpu: "1" }
      volumeMounts:
        - { name: dshm, mountPath: /dev/shm }
  volumes:
    - name: dshm
      emptyDir: { medium: Memory, sizeLimit: 32Gi }
```

`kubectl apply` 后拿到 Pod IP（`kubectl get pod rlinf-sim -o wide`），在 Pod 里启动需要的服务：

```bash
# 渲染服务（LIBERO）：不需要仿真资产。--gpus 取 GPU 编号（逗号分隔），不是数量。
# 渲染服务端的 MuJoCo 版本必须与训练端一致：π₀.₅（openpi，MuJoCo 3.8）和
# GR00T（gr00t_n1d7，MuJoCo 3.6）的 venv 版本不同，两个模型都用时各起一个服务
kubectl exec rlinf-sim -n rlinf -- bash -c \
  'source switch_env openpi && MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
   heteropulse-render --port 18990 --gpus 0 --procs-per-gpu 4'

# env 服务（ManiSkill）：需要 RLinf 源码与 ManiSkill 任务资产（见第二部分第 11 节）
kubectl exec rlinf-sim -n rlinf -- bash -c \
  'source switch_env openpi && cd /root/RLinf && PYTHONPATH=/root/RLinf \
   MUJOCO_GL=egl PYOPENGL_PLATFORM=egl ROBOT_PLATFORM=maniskill \
   python -m rlinf.envs.remote.env_server --port 18991 --gpus 0'
```

## 2. 让训练连上仿真服务

LIBERO（π₀.₅ 与 GR00T 相同）在原有训练命令上追加一行即可，物理仍在训练机上：

```text
++env.train.remote_render.address=<rlinf-sim 的 Pod IP>:18990
```

ManiSkill 整 env 远程还要把 env worker 放到不占卡的节点组上：

```text
"~cluster.component_placement" \
"+cluster.component_placement={actor: 0-7, rollout: 0-7, env: {node_group: sim, placement: \"0:0\"}}" \
"+cluster.node_groups=[{label: sim, node_ranks: 0, ignore_hardware: true}]" \
++env.train.remote.address=<rlinf-sim 的 Pod IP>:18991
```

远程训练的健康状况看 `time/env/env/remote_{round_trip,server,transfer}`（渲染远程为 `remote_render_*`）：`remote_transfer` 接近零说明网络不是瓶颈。配置校验会拒绝与远程不兼容的功能组合（逐步视频录制、数据采集、外部奖励模型等），报错信息会说明原因。

## 3. 950PR 配 NVIDIA 仿真卡

950PR 做训练、NVIDIA 卡做仿真的组合与上面相同：仿真服务跑在 GPU 机器上（裸机或容器均可），950PR 容器内的训练命令追加同样的 `remote_render.address` 或 `remote.address` 覆盖。LIBERO 选渲染远程（一张 L20 或 4090 可以带满 16 张 950PR），ManiSkill 选整 env 远程（开 MPS 后两张 950PR 共用一张仿真卡）。配比与实测数据见 [远程仿真报告](docs/performance/remote_sim_ascend950pr.md)。

> 本轮发布在 K8s 集群内验证了两种切法的完整链路；950PR 到仿真机的组网未在本轮复测，部署步骤沿用上一轮验证过的流程。

---

# 五、常见问题

## 部署阶段

| 现象 | 原因与处理方式 |
|---|---|
| 安装时提示缺少 `image.tag` 或 `persistence.storageClass` | Chart 不预设这两项，需在 values 中补充 |
| 提示 `dashboard.auth.enabled=true is required` | 通过 API 网关发布面板时必须启用认证，参见部署第 2 节 |
| Pod 停留在 `1/2`，`dashboard` 容器反复重启 | 面板镜像版本过低，不支持注入的认证配置。请使用支持 `RLINF_DASHBOARD_AUTH_MODE` 的镜像版本。该拦截是预期行为，用于避免旧版本忽略凭据后对外提供无鉴权服务 |
| 容器报 `CreateContainerConfigError` | `existingSecret` 指定的 Secret 不存在。Helm 不校验集群中是否存在该资源，安装会成功但容器无法启动 |
| `helm upgrade` 执行成功，但 Pod 仍运行旧镜像 | Pod 处于非 Ready 状态时，StatefulSet 滚动更新不会推进。执行 `kubectl delete pod rlinf-0 -n "${NS}"` 使其按新模板重建 |
| Ingress 长时间没有访问地址 | 查看网关是否已 `Running`：`kubectl get apiginstance rlinf-apig -n "${NS}"`。若为 `Pending` 或创建失败，见下一行 |
| 网关状态为创建失败 | 常见原因是账号余额不足或子网可用 IP 不足。CR 与 controller 日志都不会给出原因，需到 API 网关控制台查看实例状态 |
| `kubectl` 能拿到实例 ID、`PHASE` 也是 `Running`，但 API 网关控制台里找不到该实例 | 平台侧的网关已经不存在了，CR 里的 `status` 是过期残留：controller 遇到这种情况不会把 `phase` 退回去，Ingress 上几天前写入的 `ADDRESS` 也不会被清除，所以这两项都不能作为判据。确认方式是看 controller 日志，若持续每 5 秒刷 `create gateway error ... apig instance not found` 即可坐实：<br>`kubectl logs -n kube-system deploy/apig-controller \| grep rlinf-apig \| tail`<br>（`kubectl get events -A \| grep ReconcileAPIGFailed` 同样能看到）。处理方式是删掉这个孤儿 CR 让 Helm 重建：<br>`kubectl delete apiginstance rlinf-apig -n "${NS}"`<br>`helm upgrade rlinf <chart> -n "${NS}" --reuse-values`<br>该 CR 带 finalizer，平台对象已不存在时 controller 通常会自行摘除；若 delete 长时间不返回，需手动清空 `metadata.finalizers` |
| `helm upgrade` 报 `spec.id: Forbidden: forbidden to update` | `apig.create=true` 时填了 `apig.existingId`。清空该值后重新 upgrade |
| 无法获取公网访问域名 | 域名只能在 API 网关控制台的服务列表中查询，`kubectl` 无法获取 |

## 训练阶段

| 现象 | 原因与处理方式 |
|---|---|
| 面板中不显示训练任务 | `LOG_DIR` 须位于 `dashboard.logsPath`（默认 `/workspace/RLinf/logs`）之下 |
| 任务长时间处于 pending 状态 | 模型与环境仍在初始化，可查看 `${LOG_DIR}/run.log` |
| `metrics.log` 不存在 | 第一个 RL step 尚未完成，可继续查看 `run.log` |
| Hydra 报 `Key ... is not in struct` | 配置中未预定义的键需保留 `+` 前缀，如 `+actor.sync_weight_no_wait=true` |
| `oniond download` 找不到模型 | 具身模型与资产在 `ai-infra` 桶，先 `export BUCKET=ai-infra` |
| ManiSkill 报 `No such file or directory: ...maniskill/assets/carrot/...` | 任务资产没有拷入源码树，见第二部分第 11 节或第三部分第 2 节 |
| 950PR 日志出现 `No module named 'acl'`、`Failed to detect NPU type` | Ray 探测 NPU 型号的提示，不影响训练，worker 仍按 placement 使用 NPU |
| 远程仿真连接被拒，提示代码哈希不一致 | 训练机与仿真机的 `rlinf/envs` 版本不同，对齐镜像或源码后重试 |
| 首个 step 耗时明显偏长 | 模型与环境初始化的固有开销。启用图编译时还包含首次编译时间，不应据此判断稳态性能 |
| 训练异常退出后残留 Ray 进程 | 执行 `ray stop --force` 后重新启动训练 |

## 面板运维

面板以独立容器方式运行，日志通过 kubectl 查看：

```bash
kubectl logs -f rlinf-0 -n "${NS}" -c dashboard
```

更新 Secret 中的凭据后，只需重启该 Sidecar，正在运行的训练不受影响：

```bash
kubectl exec -n "${NS}" rlinf-0 -c dashboard -- sh -c 'kill -TERM 1'
```

启用或关闭认证、修改 Secret 名称或 key 名称、变更镜像版本，都会改动 Pod 模板并触发整个 Pod
重建，建议在没有训练任务运行时执行。
