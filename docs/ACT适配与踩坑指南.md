# ACT 适配与踩坑指南（push_cube 场景）

> 面向 **LeRobot 0.7.0（2026 定制版）** + 自定义 MuJoCo Panda 推方块环境。
> 本指南合并了早期「适配记录」与「踩坑记录」两份文档：把 `mujoco-studio-lab` 的仿真
> 完整接入 ACT（Action Chunking with Transformers）训练与闭环评估，并沉淀全部踩坑。
> 所有命令均在 **13 服务器容器** 内执行；仿真/离屏渲染用 `mujoco` 环境，
> 数据集/环境/训练用 `lerobot` 环境。所有字段以容器内真实源码为准。

---

## 0. 环境分工与前置条件

| 用途 | conda 环境 | 关键包 |
|---|---|---|
| 仿真可视化 / 专家演示离屏录制 | `mujoco` | mujoco 4.0.1, opencv, pillow, pyarrow |
| 数据集 / 环境接入 / ACT 训练 / 评估 | `lerobot` | lerobot 0.7.0, mujoco 4.0.1（补装）, accelerate 1.16.0 |

```bash
conda activate lerobot
# 若缺失：
pip install "accelerate>=1.0,<2.0"   # 训练必需
pip install mujoco==4.0.1            # 环境评估渲染必需（lerobot 环境原本没有）
```

**GPU 说明（已修正）**：早期文档曾误判"容器无 GPU"，根因是把 `/dev/dri`（DRM）与
`/dev/nvidia*`（NVIDIA）混淆，且当时 torch 为 cu132 与驱动 12.4 不匹配。现已将
`lerobot` 环境修为 `torch 2.6.0+cu124`，CUDA 正常可用，训练速度从 CPU 0.1 step/s
提升到 ~28 step/s（约 280 倍）。详见《GPU加速可用性纠正与修复》与
《ACT调优与失败分析》基线一节。

---

## 1. 自定义数据集制作规范

### 1.1 采用 LeRobot 原生 v3 格式（务必）

任务书里给出的 `train/episode_*.parquet` + `meta/features.json` 是**旧式/示意结构**，
LeRobot 0.7.0 无法原生加载。真实 v3 结构如下（`data/push_cube_demos/`）：

```
push_cube_demos/
├── meta/
│   ├── info.json          # features / splits / 帧数 / fps（核心）
│   ├── stats.json         # 各字段 min/max/mean/std（训练归一化用）
│   ├── features.json      # 附加：features 的独立可读定义（不破坏加载）
│   └── tasks.parquet      # 任务描述表
├── data/chunk-000/file-000.parquet    # 帧表：每行的 obs/action/索引字段
└── videos/chunk-000/observation.images.main/mp4/*.mp4   # 图像序列（AV1/H264）
```

### 1.2 字段对齐硬要求

| 字段 | 形状 / 类型 | 说明 |
|---|---|---|
| `observation.images.main` | `(3, 224, 224)` float32，值域 `[0,1]` | 主相机 RGB；pyav 解码后已归一化到 `[0,1]` |
| `observation.state` | `(13,)` float32 | Panda 关节 qpos（9）+ gripper（2）+ 末端/方块信息（2） |
| `action` | `(4,)` float32 | `[dx, dy, dz, gripper]`，mocap 末端位移增量 |
| `timestamp` | float32 | `frame_index / fps` |
| `episode_index` / `frame_index` / `index` | int64 | 全局/回合内帧号，连续递增 |

**8:2 划分**：通过 `info.json` 的 `splits` 声明，加载时用
`LeRobotDataset(..., episodes=[...])` 按回合索引取 train/val。
`LeRobotDataset` 没有 `split` 参数，只有 `episodes`。

### 1.3 归一化统计量（`meta/stats.json`）

由 `scripts/prepare_dataset.py` 直接从 parquet 重算，写入每个字段的 `mean/std/min/max`：

- action mean ≈ `[0.0184, -0.0033, -0.0018, 0]`，std ≈ `[0.0049, 0.0021, 0.0014, 0]`
- gripper 维是常量（std=0）：训练侧与环境侧都做**除零保护**（std<1e-8 时置 1）
- 实测归一化后 action 范围 `[-3.75, 2.13]`，有限、无异常值

校验脚本：`scripts/verify_dataset.py`（原生加载 → batch shape/dtype → 随机帧时空对齐可视化）。

---

## 2. 自定义环境接入步骤

### 2.1 配置字段映射（任务书描述 → 0.7.0 真实字段）

| 任务书字段 | 真实字段 / 机制 | 说明 |
|---|---|---|
| `dataset_repo_id`（本地路径） | `dataset.repo_id` + `dataset.root` | `repo_id` 只是逻辑名，真正定位本地数据靠 `root` |
| `env.name: push_cube` | `env.type: push_cube` + `env.task` | `@EnvConfig.register_subclass("push_cube")` 注册，draccus 按 `type` 解析 |
| `policy.action_dim: 4` | **无此字段** | 动作维度由数据集 `output_features["action"].shape=[4]` **自动推断** |
| `chunk_size: 20` | `policy.chunk_size` + `policy.n_action_steps` | `n_action_steps <= chunk_size`，否则配置校验报错 |
| `num_epochs: 2` | **无此字段**，用 `steps` | LeRobot 训练是 step 驱动，1 epoch ≈ 帧数/batch 步 |

注册机制对照：无 `BaseEnv` 基类（环境本体是 `gym.Env` 子类）；官方 rollout 走
`lerobot.scripts.lerobot_eval.rollout()` / `eval_policy()`。

### 2.2 适配层要点（`envs/lerobot_push_cube_env.py`）

1. **观测键**用 LeRobot 标准常量：`observation.images.main`（uint8→float `[0,1]` 由 processor 处理）、
   `observation.state`，与数据集 100% 一致。
2. **`step(action)` 接收归一化动作**，内部按 `stats.json` 反归一化
   `raw = norm * std + mean`，clip 到仿真动作边界后驱动 mocap+weld；
   gripper 常量维 std=0 已防除零。
3. **离屏渲染**：`render()` 返回当前帧 RGB（uint8 HWC），底层用 `mujoco.Renderer` +
   `MUJOCO_GL=egl`（启动脚本导出），**不启动 WebViewer**。
4. **注册两个 gym id**：canonical（键名直出）与 raw（`pixels`/`agent_pos`，
   供 LeRobot gym 集成的 `canonical_observation` 转换）。

验证脚本：`scripts/test_lerobot_push_cube.py`（10 步随机交互）、
`scripts/rollout_lerobot_push_cube.py`（官方 rollout + 随机策略 + 评估视频）。

---

## 3. 常见报错与解决方案（5 个坑汇总）

| # | 现象 | 根因 | 解决 |
|---|---|---|---|
| 坑1 | `ImportError: 'accelerate' is required` | lerobot 环境缺 training extra | `pip install accelerate==1.16.0`（不必装整个 `lerobot[training]`） |
| 坑2 | `Couldn't find a choice class for 'push_cube'` | `register_third_party_plugins()` 只扫描 pip 包，本地环境包不会被自动导入 | 写 wrapper（`scripts/train_act_push_cube.py`），在 import 官方训练入口**之前** import 环境模块触发注册——顺序至关重要 |
| 坑3 | `FileExistsError`（output_dir） | `resume=false` 要求目录不存在 | 启动脚本先 `rm -rf "${OUTPUT_DIR}"` |
| 坑4 | 初始 `loss≈29` | 默认 `kl_weight=10` 放大 KLD | 降到 `1.0`；缩小网络适配训练速度 |
| 坑5 | 评估黑屏 / 渲染报错 | 无显示器、GL 后端错误 | `export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` |
| — | `CUDA initialization ... driver too old` | torch cu132 vs 驱动 12.4（历史问题） | 已修复为 cu124，见第 0 节 |
| — | 动作维度报错 | `n_action_steps > chunk_size` | 令 `n_action_steps <= chunk_size` |
| — | `torchcodec not available` 警告 | 平台无 torchcodec | 自动回退 pyav，忽略 |

**AMP 特别说明**：CPU 上 bf16 autocast 实测**慢 3.4×**（fp32 0.94s vs bf16 3.27s），
故 `accelerator.mixed_precision` 保持 `no`。GPU 上启用方式：
`--accelerator.mixed_precision=bf16`（fp16 需 CUDA）。
另有一个 GPU 场景的坑：bf16 下 LeRobot 内置 eval rollout 的 `.numpy()` 会抛
`BFloat16` 错误中断训练，评估阶段需 fp32（见《ACT调优与失败分析》基线一节）。

---

## 4. 冒烟与基线验证结果

### 4.1 冒烟训练（100 步，验证链路而非性能）

配置 `configs/act_push_cube.yaml`；数据集 183 帧 / 5 episodes / fps50；模型缩小至 12M
参数（`dim_model=512→128`、`latent_dim=32→8` 等，只影响收敛质量，不影响链路正确性）。

| step | epoch | loss | l1_loss | kld_loss |
|---|---|---|---|---|
| 10 | 0.44 | 1.781 | 0.684 | 1.097 |
| 50 | 2.19 | 0.937 | 0.422 | 0.515 |
| 100 | 4.37 | **0.533** | 0.371 | 0.162 |

loss 从 1.781 单调下降至 0.533，无 NaN/发散；评估视频 50 帧/224×224/50fps 正常产出，
末帧末端已推进到红盘位置（动作方向正确）；checkpoint 含 `config.json`、
`model.safetensors`、`policy_pre/postprocessor.json`、`train_config.json`，
与数据集 100% 对齐。

### 4.2 10 epoch 完整基线（`configs/act_baseline.yaml`）

steps=230（≈10 epoch），batch=8，`TRAIN_EXIT=0`，无 NaN。loss 收敛到 0.334，
KLD 项从 1.10 降到 0.045。闭环评估成功率 0% 属预期（模型为缩小版 + 小数据），
本基线定位是**可复现的训练基线**，不追求成功率。

### 4.3 三次连续小训练稳定性（联调）

不同 seed（2001/2002/2003）各跑 30 步：loss 分别 `2.313→1.635`、`2.164→1.617`、
`2.519→1.761`，全部单调下降，无 NaN/traceback，正常结束 → **无偶发 bug，链路稳定**。

### 4.4 效率优化实测

| 优化项 | 做法 | 实测效果 |
|---|---|---|
| 数据缓存 | `persistent_workers=true` + `num_workers=4` + `prefetch_factor=4` | `data_s` 首步 1.4~1.8s → 后续 0.012s |
| 混合精度 AMP | CPU 上试 bf16 autocast | 慢 3.4× → 关闭；GPU 场景改用 bf16 |
| 评估频率 | `env_eval_freq≈5 epoch` | 减少环境交互开销 |
| 离屏渲染 | `MUJOCO_GL=egl` + `PYOPENGL_PLATFORM=egl` | 无显示器正常渲染评估视频 |

**归一化核验**：图像 float32 `[0,1]` ✓；action 经 stats mean/std 归一化范围
`[-3.75,2.13]` 有限 ✓；gripper 常量维已防除零 ✓。

---

## 5. 核心超参数速查

| 参数 | 当前值 | 作用 | 调参方向 |
|---|---|---|---|
| `policy.chunk_size` | 20 | 一次预测的动作序列长度 | 实测本任务最优 40~50（见 chunk 消融） |
| `policy.n_action_steps` | 20 | 每次实际执行的动作数 | ≤ chunk_size |
| `policy.kl_weight` | 1.0 | CVAE 的 KL 正则权重 | 1→10 影响 loss 量级与探索性 |
| `policy.latent_dim` | 8 | CVAE 隐变量维度 | 正式可调至 32 |
| `policy.vision_backbone` | resnet18 | 图像编码器 | 正式可用 resnet34/50 |
| `policy.dim_model` | 128 | Transformer 隐维 | 越大容量越高 |
| `policy.optimizer_lr` | 1e-5 | 学习率 | 消融已证伪 1e-4/3e-4/5e-4 |
| `steps` | 按需 | 训练总步数 | 小数据勿盲加（过拟合，见复盘记录） |
| `batch_size` | 8~32 | 批大小 | 显存允许可增大（A6000 49G 实测 32 稳定） |
| `env_eval_freq` | ≈5 epoch | 闭环评估间隔 | 评估贵可增大 |
| `accelerator.mixed_precision` | no | AMP | GPU 训练用 bf16（评估须 fp32） |

> 最终最优配置为 **chunk40 + lr1e-5 + batch32 + cosine 调度**（成功率 60%），
> 完整调优过程见《ACT调优与失败分析》与《ACT动作分块消融报告》。

---

## 6. 一键复现

```bash
conda activate lerobot
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cd ${ZOO}
# 冒烟（100 步）：
STEPS=100 bash scripts/train_act_push_cube.sh
# 基线（10 epoch）：
CONFIG=${STUDIO_LAB_ROOT}/configs/act_baseline.yaml \
OUTPUT_DIR=${OUTPUTS_DIR}/act_push_cube_baseline \
bash scripts/train_act_push_cube.sh
```

产物：`output_dir/checkpoints/<step>/pretrained_model/`（模型）、
`output_dir/eval/videos_step_*/push_cube_0/eval_episode_0.mp4`（闭环评估视频）。
