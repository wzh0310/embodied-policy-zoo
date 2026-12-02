# embodied-policy-zoo

> 面向桌面操作的具身策略算法仓库：以 Franka Panda 推立方体为任务，
> 覆盖**模仿学习（ACT/BC）**与**在线强化学习（状态 PPO / 视觉 PPO）**两条主线，
> 做训练、量化评估、泛化测试与横向对比。

本仓库是 `embodied-policy-zoo` 系列的**纯策略（算法）仓库**：消费兄弟仓库
[`mujoco-studio-lab`](https://github.com/wzh0310/mujoco-studio-lab) 导出的环境、专家演示数据，
聚焦「给定数据集与环境，如何训练、评估、对比不同范式的策略」。仿真场景、Gym 环境、
数据生成均不在本仓库，通过 `STUDIO_LAB_ROOT` 引用。**全程使用末端笛卡尔增量控制，
不涉及底层关节力矩控制。** 目前策略库已同时具备模仿学习与在线 RL 两大核心能力，
里程碑标记见 `v0.2.0-rl-ready`。

---

## 目录

- [1. 项目背景](#1-项目背景)
- [2. 任务与环境](#2-任务与环境)
- [3. 核心实现](#3-核心实现)
- [4. 环境依赖与快速上手](#4-环境依赖与快速上手)
- [5. 实验结果](#5-实验结果)
- [6. 效果演示](#6-效果演示)
- [7. 在线强化学习](#7-在线强化学习)
- [8. 离线强化学习（IQL）](#8-离线强化学习iql)
- [9. Decision Transformer 序列建模](#9-decision-transformer-序列建模)
- [10. 后续规划](#10-后续规划)
- [附录：仓库结构与文档索引](#附录仓库结构与文档索引)

---

## 1. 项目背景

视觉输入的具身模仿学习面临两个核心困难：

1. **误差累积**：逐步行为克隆在长时程操作中，微小误差会不断放大，导致轨迹漂移。
2. **多峰性**：同一观测下存在多种合理动作，简单回归会输出"折中动作"。

ACT（Action Chunking with Transformers）用**动作分块**与**CVAE 建模条件分布**应对上述问题。
本项目在 Panda 推立方体任务上落地 ACT，并与行为克隆（BC）在完全相同的数据、编码器、
训练配置和测试集下做公平对比，量化 ACT 的算法价值，形成可复现的策略基线。

**核心结论（先说结果）**：在同一批 50 个固定种子上，ACT 成功率 **50.0%** vs BC **42.0%**，
位置误差 **5.55cm** vs **12.25cm**（降低 55%）——ACT 的优势来自分块带来的轨迹连贯性，
而非单帧拟合精度（BC 的验证集动作 MSE 反而略低）。

---

## 2. 任务与环境

### 2.1 PushCube 任务

Franka Panda 机械臂将桌面上的立方体推入红色目标圆盘区域。立方体初始位置带随机偏移，
机械臂需通过相机观测判断相对方位并输出连续的末端位移。

### 2.2 观测与动作空间

| 空间 | 字段 | 形状 | 说明 |
|---|---|---|---|
| 观测 | `observation.images.main` | `224×224×3` uint8 | 第一人称俯视 RGB，策略的唯一视觉输入 |
| 观测 | `observation.state` | 低维 float32 | 夹爪位置 + 立方体位置（本体状态） |
| 动作 | `action` | 4 维 float32 | `[dx, dy, dz, gripper]`：**末端笛卡尔增量** |

> **关键约束**：输出是末端执行器在小时间步内的**位移增量**（每维约 ±0.02m），
> 经 MuJoCo `mocap + weld` 驱动机械臂；`gripper` 该任务恒为 0。
> **不涉及关节角度/力矩等底层控制**，因此属于纯策略层问题。

### 2.3 跨仓分工

| 职责 | 仓库 |
|---|---|
| MJCF 场景 / Gym 环境 / LeRobot 环境注册 / 专家数据采集 | [`mujoco-studio-lab`](https://github.com/wzh0310/mujoco-studio-lab) |
| 策略训练 / 评估 / 消融 / 量化基线（本仓库） | `embodied-policy-zoo` |

---

### 2.4 技术链路（四仓闭环）

> **一键接入上游环境**：[`docs/一键接入mujoco自定义环境.md`](docs/一键接入mujoco自定义环境.md) —— 源码路径注册 / editable 安装、冒烟验证与训练接入，无需重复搭环境。

四仓围绕**同一主线：面向桌面操作的具身智能算法研究**。以 MuJoCo `PushCube-v0`（Panda 推立方体到红色目标圆盘）为统一任务载体，纯仿真算法验证，不涉及底层控制或实机部署。统一技术链路如下（点击仓库名跳转）：

```
mujoco-studio-lab（环境与数据） → embodied-policy-zoo（策略学习） → vla-world-model-lab（世界模型 / VLA） → embodied-portfolio（汇总展示）
```

| 环节 | 仓库 | 在本链路中的职责 |
|---|---|---|
| ① 环境与数据 | [mujoco-studio-lab](https://github.com/wzh0310/mujoco-studio-lab) | MJCF 场景、`PushCube-v0` Gym/LeRobot 环境、专家轨迹采集、224×224 观测与奖励定义 |
| ② 策略学习 | [embodied-policy-zoo](https://github.com/wzh0310/embodied-policy-zoo) | 消费 ① 的环境与数据，统一实现 BC / ACT / PPO / IQL / DT，做评估、消融与泛化基准 |
| ③ 世界模型 / VLA | [vla-world-model-lab](https://github.com/wzh0310/vla-world-model-lab) | 复用 ① 的轨迹与 ② 的对比口径，做 RSSM 动力学、想象策略、语言条件化与 OpenVLA LoRA 微调 |
| ④ 汇总展示 | [embodied-portfolio](https://github.com/wzh0310/embodied-portfolio) | 汇总前三仓的结果、图表与演示，作为 GitHub Pages 主页 / 博客 / 面试素材入口 |

**统一术语口径**（四仓一致，避免同概念异名）：任务统一称 `PushCube`（推立方体到红色目标区）；Gym 环境 ID 统一为 `PushCube-v0`，LeRobot 命名空间为 `gym_push_cube/PushCube-v0`；观测为 `image` 224×224×3 uint8 与 `state` 13 维；动作为 `[dx,dy,dz,gripper]` 4 维末端增量；成功判据统一为立方体中心距目标 **< 0.03 m**；环境依赖分别用 `mujoco`（采集）、`lerobot`（策略）、`vla`（世界模型 / VLA）三个 conda 环境，兄弟仓库路径统一由 `STUDIO_LAB_ROOT` 推导。

## 3. 核心实现

### 3.1 算法架构（数据流）

```
[224×224 RGB 图像] ──> ImageNet 预训练 ResNet-18 ──┐
                                                    ├─> Transformer 编码器 ──> CVAE 先验/解码器
[本体状态 state] ──────> 线性投影 ─────────────────┘                              │
                                                                                  ▼
                                                                  未来 chunk_size 步动作序列
                                                                                  │
                                                                    动作队列按 n_action_steps 消费
                                                                                  ▼
                                                                  末端增量 [dx,dy,dz,gripper] ──> 环境
```

- 本仓库最优配置：`chunk_size = n_action_steps = 40`，ImageNet ResNet-18，
  单层 Transformer（dim_model=128, n_heads=8）+ 8 维 latent，4000 步训练、batch 32、
  lr 1e-5、余弦退火。
- BC 基线为 LeRobot 原生等价实现：ACT 关闭 CVAE（`use_vae:false`）+ 关闭分块（`chunk_size=1`），
  共享同一编码器与数据，因此**唯一变量是算法本身**。

### 3.2 关键技术点

| 技术点 | 作用 | 本仓库实践 |
|---|---|---|
| **预训练视觉迁移** | 用 ImageNet 权重初始化 ResNet-18，缓解小数据过拟合 | 所有 ACT/BC 配置统一启用 |
| **动作分块（Action Chunking）** | 一次预测未来多步，降低决策频率，抑制误差累积 | chunk 4/8/16/20/30/40/50 全量消融；本任务在 40 附近出现突破 |
| **CVAE 多峰建模** | 建模"观测→动作序列"的条件分布，推理取确定性先验 | BC 对照实验证明其净增益 |
| **数据增强** | 图像增强缓解分布偏移 | 短训有效，但完整训练下反而有害（见消融报告），最终最优配置未启用 |
| **动作归一化** | mean/std 归一化 + checkpoint 自带 postprocessor 反归一化 | 推理端严禁二次反归一化（见复盘文档） |

### 3.3 仓库结构

```
embodied-policy-zoo/
├── algos/ppo/        # 在线 RL：train_state/rgb/vision_ppo + 增强/奖励 wrapper
├── configs/          # 训练配置 + generalization_scenes.json（50 个统一泛化场景）
├── utils/            # 评估 / 录屏 / 日志工具（含 evaluate_vision.py）
├── envs/             # 环境适配层（对接 mujoco-studio-lab 的 pushcube-envs 包）
├── scripts/          # 训练 / 评估 / 泛化 / 消融 / 绘图 / 演示录制（含 run.py 一键入口）
├── results/          # 实验图表、量化表格、日志
├── assets/           # 演示视频、结果截图
├── docs/             # 深度技术文档
└── README.md
```

---

## 4. 环境依赖与快速上手

**一键入口（配置驱动）**：根目录 `requirements.txt` / `environment.yml` 对应 `lerobot`
环境（Python 3.12 + LeRobot 0.7.0）；默认参数见 `configs/default.yaml` 与
`configs/README.md`。

```bash
python train.py --dry-run
python eval.py --set eval.args.checkpoint=<checkpoint 绝对路径>
python demo.py --dry-run
```

`--set` 可覆盖任意点分路径参数，`--config` 可切换整份配置；兄弟仓库路径由
`STUDIO_LAB_ROOT` 或配置中的 `paths` 段推导，无需硬编码绝对路径。
以下为原有分步命令：


### 4.1 环境依赖

核心组合（实测可用）：Python 3.12、PyTorch 2.6.0+cu124、LeRobot 0.7.0、
gymnasium 1.4.0、mujoco 4.0.1、CUDA 12.4。完整版本见 [`requirements.txt`](requirements.txt)。

```bash
# 由 requirements.txt 安装（PyTorch 需按文件顶部注释用 cu124 源单独安装）
pip install -r requirements.txt
# 克隆兄弟仓库并声明路径（本仓库脚本据此加载环境和数据）
git clone https://github.com/wzh0310/mujoco-studio-lab ../mujoco-studio-lab
export STUDIO_LAB_ROOT=$(pwd)/../mujoco-studio-lab
```

> PyTorch 说明：宿主机驱动支持 CUDA 12.4，故用 `torch 2.6.0+cu124`；
> cu124 是与驱动匹配的最高官方 wheel，不盲目升级。

### 4.2 三步复现

```bash
# 步骤 1：训练（--algo 指定算法，--config 指定配置）
python scripts/run.py train --algo act \
  --config configs/act_push_cube/ablation/chunk40.yaml --steps 4000 --device cuda

# 步骤 2：评估（固定 50 种子，输出量化指标）
python scripts/run.py eval \
  --checkpoint ../outputs/act_chunk40/checkpoints/004000 \
  --out results/metrics/my_eval.json

# 步骤 3：录制演示（双视角短视频）
python scripts/run.py record --checkpoint ../outputs/act_chunk40/checkpoints/004000
```

> 快速冒烟（验证全链路，单进程避免数据加载 worker 死锁）：
> ```bash
> python scripts/run.py train --algo bc \
>   --config configs/act_push_cube/bc_baseline.yaml --steps 5 \
>   --num-workers 0 --output-dir /tmp/zoo_smoke --force
> ```

配置中的 `${STUDIO_LAB_ROOT}` / `${OUTPUTS_DIR}` 会在训练入口自动展开，
克隆到任意机器都无需改配置。`python scripts/run.py --help` 查看全部一键子命令
（训练/对齐评估/动作 MSE/checkpoint 曲线/数据量消融/绘图）。

> `scripts/run.py plot` 读取兄弟产物目录 `${OUTPUTS_DIR}`（默认 `../outputs`）中的训练日志；全新克隆若尚未训练，可跳过绘图，或先把日志放到该目录后重跑。

---

## 5. 实验结果

### 5.0 五算法统一基准（最终口径，±3cm 随机起点 / seed 0 / 100 回合）

全部算法接入统一 `BasePolicy` 接口后用同一协议复评，结果由
`scripts/run_benchmarks.py` 自动产出、`scripts/plot_benchmarks.py` 出图
（四张图见 `results/BENCH_*.png`，口径说明见
[`results/BENCHMARK_FIGURES_README.md`](results/BENCHMARK_FIGURES_README.md)）：

| 算法 | 成功率 | 平均奖励 | 备注 |
|---|---|---|---|
| **IQL-state** | **55%** | +5.08 | expert-only，τ=0.8 |
| **DT-state** | **55%** | +5.33 | mix20 调优，target_return=8 |
| DT-vision | 20% | +1.40 | 视觉编码器冻结微调 |
| PPO-state | 0% | −1.86 | 在线 10 万步（基准口径） |
| PPO-vision | 0% | −2.49 | 基准口径；旧协议最优 checkpoint 43.7% |

三条对比维度（详见[统一基准对比报告](docs/统一基准对比报告.md)）：

- **性能**：离线 RL（IQL/DT 55%）> 模仿学习（ACT 33%/BC 26%，同一口径单独评估）
  > 在线 RL。
- **样本效率**（10/30/100 条）：IQL 13/17/47% 单调上升；DT 受 target_return
  标定影响非单调（13/50/20%），印证"换数据规模必须重标定"。
- **泛化性**（±1→±3cm）：DT 最平坦（56→48%），IQL 衰减最陡（96→62%），
  在线 RL 绝对值低但最抗分布偏移。

补充消融：IQL 分位数系数 τ 消融（`scripts/ablate_iql_tau.py`）表明
τ≤0.7 明确有害、0.8–0.9 适合 expert-only 数据，见对比报告第 6 节。


### 5.1 ACT vs BC 量化对比（可直接用于文档/简历）

统一协议：50 个固定种子、同一测试集；动作 MSE 由 teacher-forcing 在 13 条 held-out
episode（488 帧）上计算。

| 算法 | 任务成功率 | 平均完成步数 | 最终位置误差 (cm) | 验证集动作 MSE |
| --- | --- | --- | --- | --- |
| BC | 42.0% (21/50) | 34.33 | 12.25 | 3.24e-06 |
| ACT (chunk40) | **50.0% (25/50)** | 35.12 | **5.55** | 3.71e-06 |

**反直觉洞察**：BC 的单帧动作 MSE 反而略低，说明 ACT 的优势不在单帧拟合精度，
而在分块规划带来的轨迹连贯性——与 chunk 消融中 ACT 方向翻转率降至 0 的结论相互印证。
详见 [`docs/ACT与BC定量对比报告.md`](docs/ACT与BC定量对比报告.md) 与
[`docs/ACT与BC定量对比报告.md`](docs/ACT与BC定量对比报告.md)。

### 5.2 训练曲线

![训练与验证损失对比](results/metrics/LOSS_CURVE_COMPARISON.png)

![成功率随 checkpoint 步数变化](results/metrics/SUCCESS_CURVE.png)

说明：训练曲线统一用归一化空间的 L1 重建损失（ACT 的 total loss 含 CVAE 的 KL 项、
BC 无 KL，直接比总损失不公平）；成功率曲线来自 8 个 checkpoint × 50 种子的评估，
BC@4000=42% 与主评估交叉验证一致。

### 5.3 数据量消融

固定最优 ACT 配置，仅改变演示数量：

| 演示数量 | 20 | 40 | 63（全量） |
| --- | --- | --- | --- |
| 成功率 | 24.0% | 34.0% | 50.0% |

![数据量-成功率曲线](results/metrics/DATA_ABLATION_CURVE.png)

结论与边界：成功率随数据量单调上升；合并数据集仅 63 条成功演示，100 条不可达；
本实验未支持"数据越少 ACT 优势越大"的假设（缺小数据 BC 配对），已诚实记录。
详见 [`docs/数据量消融实验报告.md`](docs/数据量消融实验报告.md)。

### 5.4 失败分析

基线失败中"推偏/方向控制不准"占主导（含过推类共 95.2%），把立方体初始偏移从 ±3cm
缩窄到 ±1cm 成功率仍仅 26.7%——瓶颈是模型方向控制能力，而非初始分布难度。
详见 [`docs/ACT调优与失败分析.md`](docs/ACT调优与失败分析.md)。

---

## 6. 效果演示

**演示短视频**（13.8 秒，4 个真实成功回合，双视角：左第三人称全景 / 右第一人称观测）：

[▶ 打开演示视频 demo_short.mp4](assets/videos/demo_short.mp4)

<p align="center">
<img src="assets/figures/demo_short_preview.png" width="70%" alt="演示视频双视角预览" />
</p>

| 视频 | 内容 | 路径 |
|---|---|---|
| 演示短视频 | 4 个成功回合合成，13.8 秒双视角 | [`demo_short.mp4`](assets/videos/demo_short.mp4) |
| 双视角演示 | 第三人称 + 第一人称成功回合逐帧推理 | [`dual_view.mp4`](assets/videos/dual_view.mp4) |
| 成功回合 | 策略单视角成功 rollout | [`success_rollout.mp4`](assets/videos/success_rollout.mp4) |
| 专家演示 | 采集的专家推动轨迹 | [`expert_demo.mp4`](assets/videos/expert_demo.mp4) |

说明见 [`docs/演示素材索引.md`](docs/演示素材索引.md)。

---

## 7. 在线强化学习

在模仿学习主线之外，本仓库构建了基于 **Stable-Baselines3** 的在线 RL 完整能力，
覆盖状态输入与视觉输入两条路线，与 ACT/BC 共享同一环境、动作空间与评估口径。
完整命令、超参与工程约束见 [`docs/在线强化学习使用指南.md`](docs/在线强化学习使用指南.md)。

### 7.1 算法原理

PPO 通过**裁剪代理目标**限制每次策略更新的幅度，在复用同批 rollout 做多轮更新的同时
避免策略崩溃，是在线 RL 的稳妥基线。本项目用 SB3 工业实现，核心工作在环境适配、
观测管线、奖励设计与实验分析，而非重复实现算法。两条路线的差异：

| 维度 | 状态 PPO | 视觉 PPO |
|---|---|---|
| 策略网络 | `MlpPolicy` | `CnnPolicy` + `NatureCNN` |
| 观测 | 13 维低维状态（含立方体/目标精确坐标） | 84×84 灰度 × 4 帧堆叠 = `(4,84,84)` |
| 感知方式 | 直接读坐标，无需重建几何 | 从像素时序隐式估计相对运动 |
| 训练量 | 12.3 万步，headless CPU 可跑 | 约 200 万步，需 GPU（CPU 6fps → GPU 209fps，35×） |
| 峰值 rollout 成功率 | 8% | 45% |
| 最优 checkpoint 复核 | 3%（200 回合） | **43.7%**（180 万步，300 回合） |

**时序信息为何关键**：在固定 4 通道 CNN 输入下做独立历史帧数消融（k=1/2/4），
泛化成功率 **8% → 14% → 20%** 单调上升——单帧灰度图不足以稳定估计相对运动，
策略高度依赖连续帧的位移线索。详见 [`帧堆叠消融实验报告.md`](docs/帧堆叠消融实验报告.md)。

### 7.2 快速上手

```bash
conda activate mujoco          # Python 3.12 / torch cu124 / SB3 / mujoco 4.x
export STUDIO_LAB_ROOT=$(pwd)/../mujoco-studio-lab

# 环境连通性自检
python scripts/verify_sb3_env.py
python scripts/verify_sb3_ppo_closedloop.py
python scripts/verify_vision_pipeline.py
```

环境基座：标准化环境 `PushCube-v0` 与 SB3 完全兼容——`SubprocVecEnv` 4 并行采样加速
（含 RGB 场景 **2.99×**、状态场景 **2.12×**），`env_checker` 双验证通过，
`MUJOCO_GL=egl` headless 渲染正常。随机策略基线（10 回合）平均奖励 -3.1491、成功率 0%。
详见 [`SB3环境搭建与闭环验证.md`](docs/SB3环境搭建与闭环验证.md)、[`SB3环境搭建与闭环验证.md`](docs/SB3环境搭建与闭环验证.md)。

### 7.3 训练命令

```bash
# 状态 PPO（默认 50 万步；MlpPolicy，headless CPU）
python algos/ppo/train_state_ppo.py
python algos/ppo/train_state_ppo.py --total-timesteps 20000 --eval-freq 5000

# 视觉 PPO（默认 200 万步；CnnPolicy + NatureCNN + 4 帧堆叠）
python algos/ppo/train_vision_ppo.py
python algos/ppo/train_vision_ppo.py --total-timesteps 10000   # 冒烟验证

# 评估 / 录制
python utils/evaluate_vision.py --model <model.zip> --episodes 300 --stochastic --device cuda
python scripts/record_vision_ppo_demo.py --success-ids 5 7 --failure-ids 0 2 --device cuda
python scripts/compose_vision_demo.py --slow-factor 4.0
```

视觉 PPO 默认超参：lr 2e-4 / n_steps 2048 / batch 256 / ent_coef 0.01 / gamma 0.99 /
`normalize_images=False`。关键约束：环境已做 CHW + [0,1] 归一化，须关闭 SB3 自带预处理；
必须先构造 PPO 再由 `learn` 触发 reset/render，否则 MuJoCo EGL 与 torch 初始化冲突段错误。
训练侧 wrapper（`algos/ppo/vision_augmentation.py` 图像增强、`guided_reward.py` 两段式势能奖励）
只在训练时启用，不污染评估确定性。

### 7.4 实验结果与三维度对比

统一协议下三组算法对比（口径说明：三组"最终成功率"来自不同评估协议，不宜比小数点；
泛化成功率是唯一严格可比列）：

| 算法 | 最终成功率 | 样本效率（达到 70% 成功率所需交互步数） | 随机场景泛化成功率 |
|---|---|---|---|
| ACT 模仿学习 | 60.0%（60 rollouts） | **未达到**，峰值 60%（约 3000 训练步） | 16.0%（8/50） |
| 状态 PPO | 3.0%（200 回合随机采样） | **未达到**，12.3 万步交互，峰值 8% | 10.0%（5/50） |
| 视觉 PPO | 43.7%（300 回合复核） | **未达到**，约 200 万步交互，峰值 45% | **20.0%（10/50）** |

**关键事实**：70% 目标三组均**未达到**，因此"达标步数"无有限值，表中记录的是各自峰值
与训练量，不虚构数字。结论：**ACT 分布内样本效率最高、泛化落差最大**（60%→16%，-44pp）；
**视觉 PPO 泛化韧性最好**（绝对成功率也最高，但掉桌 13/50，动作偏激进）；
状态 PPO 相对历史 3% 的上升来自评估口径差异，不代表泛化提升。
详见 [`统一基准对比报告.md`](docs/统一基准对比报告.md)、[`泛化性测试实验报告.md`](docs/泛化性测试实验报告.md)。

视觉 PPO 全量训练细节：200 万步（GPU 约 2.7 小时）每 10 万步存一次，末期均值 33.3%、
峰值 45%；全部 checkpoint 逐一评估，最优 180 万步 43.7%（131/300），最终模型末期退化到 5%，
印证中途取优的必要性。引导奖励量级过大致 value_loss 爆到 348~468 而弃用，稳定配置为
原始奖励 + lr1e-4 + 数据增强 + clip0.15 + grad-norm0.3。详见 [`视觉PPO训练报告.md`](docs/视觉PPO训练报告.md)。

### 7.5 演示视频与训练曲线

**视觉 PPO 演示视频**（30 秒双视角，4 倍慢放，含 2 成功 + 2 失败案例）：

[▶ 打开视觉 PPO 演示视频 VISION_PPO_DEMO.mp4](assets/videos/VISION_PPO_DEMO.mp4)

<p align="center">
<img src="assets/figures/vision_ppo_demo_preview.png" width="70%" alt="视觉 PPO 演示双视角预览" />
</p>

视频中左 = `global_cam` 第三人称全景，右 = `top_cam` 策略观测视角（与喂给 CNN 的画面同源），
每帧标注 SUCCESS / FAILURE 与场景编号；成败与泛化原始数据一致，非开环回放。
说明见 [`演示素材索引.md`](docs/演示素材索引.md)。

**训练曲线对比图**（奖励 / 成功率随步数变化，含 70% 目标线）：

<p align="center">
<img src="assets/figures/TRAINING_CURVES_REWARD.png" width="80%" alt="训练奖励与成功率曲线" />
</p>

<p align="center">
<img src="assets/figures/TRAINING_CURVES_SUCCESS.png" width="95%" alt="三组算法成功率曲线对比" />
</p>

### 7.6 避坑指南

1. **不要一开始就上高分辨率**：先用 84×84 灰度图 + 帧堆叠跑通收敛，验证算法逻辑后再升级 224×224 RGB，高分辨率会让训练速度下降 5~10 倍。
2. **不要用纯稀疏奖励训练视觉 RL**：纯稀疏奖励下视觉 PPO 几乎不可能收敛，必须保留稠密距离奖励做引导。
3. **不要自己从零实现 PPO**：SB3 的实现经工业界验证，稳定性与效率远高于手写版本；核心工作是环境适配、调参与实验分析，而非重复造轮子。
4. **注意训练算力开销**：视觉 RL 训练 CPU 占用较高，后台运行时限制线程数（如 `OMP_NUM_THREADS=4`），避免影响日常用机。

## 8. 离线强化学习（IQL）

在混合质量离线数据集（expert 50 / medium 100 / random 50，共 8527 条转移）上实现
IQL，不与环境交互即可从次优数据中提取更优策略。视觉主干复用 PPO 的 NatureCNN
（`common/vision_encoder.py`，features_dim=256），保证与在线算法对比公平。

**核心文件**：`algos/iql/{iql,replay_buffer,train_iql,eval_iql,infer_iql}.py`；
理论见 [`docs/IQL实现与调参报告.md`](docs/IQL实现与调参报告.md)，实现细节见
[`docs/IQL实现与调参报告.md`](docs/IQL实现与调参报告.md)。

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
# 视觉 IQL 训练（5 万步，GPU，每 1000 步评估 10 回合）
OMP_NUM_THREADS=4 python algos/iql/train_iql.py --obs-type vision \
    --max-steps 50000 --batch-size 256 --device cuda --eval-every 1000
# 状态路线消融
OMP_NUM_THREADS=4 python algos/iql/train_iql.py --obs-type state --max-steps 20000
# 评估 / 单条轨迹可视化
python algos/iql/eval_iql.py --ckpt <final_model.pt> --episodes 10
python algos/iql/infer_iql.py --ckpt <final_model.pt> --seed 5 --out assets/videos/iql_demo.mp4
```

三大网络（Twin Q / V / 高斯策略）与损失：Q 用 `r+γV(s')` 的 MSE 回归、V 用
expectile（τ）拟合 Q 高分位、策略用优势加权 BC（β），全程不对 OOD 动作取 max，
从机理上规避离线 RL 的分布偏移。

**调参与收敛**：τ=0.8 / β=1.0 / lr=1e-4（编码器取 1/10）+ 专家数据最佳，
100 回合随机起点评估 **55%**（目标 75% 未达，如实标注）；random 数据严重拖累策略。
详见 [`docs/IQL实现与调参报告.md`](docs/IQL实现与调参报告.md)。
评估务必带 `--randomize-start`（固定起点会让成功率二值化为 0/100）。

最佳配置复现：
```bash
OMP_NUM_THREADS=2 python algos/iql/train_iql.py --obs-type state --qualities expert \
    --max-steps 10000 --batch-size 256 --device cpu --learning-rate 0.0001 \
    --tau 0.8 --beta 1.0 --encoder-lr-ratio 0.1 --adv-normalize \
    --eval-every 1000 --eval-episodes 30 --eval-randomize-start --save-every 2000
python algos/iql/eval_iql.py --ckpt <ckpt> --episodes 100 --randomize-start
```

---

## 9. Decision Transformer 序列建模

从序列建模视角做离线 RL：把轨迹展开成 (return-to-go, state, action) token 序列，
用 GPT 式因果 Transformer 自回归预测动作，跳过值函数与 TD bootstrap。与 ACT 同属
Transformer 序列建模，但 DT 以回报目标为条件、单步自回归生成；ACT 以动作分块重建
专家行为。理论详见 [`docs/DT实现与调优报告.md`](docs/DT实现与调优报告.md)。

**序列数据加载器**：`algos/dt/sequence_dataset.py` 按回合切分混合数据集，生成长度 K
的连续片段（不跨回合），自动反向累加 return_to_go，配合时间步索引与 padding mask；
惰性采样避免视觉序列物化占用 8GB 内存。`compute_rtg()` 与 `DTSequenceDataset`
支持 vision(84×84×3) / state(13) 两路。

```bash
python -c "from algos.dt.sequence_dataset import DTSequenceDataset; \
    ds=DTSequenceDataset(K=20, obs_type='state'); print(ds.stats())"
```

**模型与训练管线**：`algos/dt/decision_transformer.py` 把每步展开为 `R,s,a` 三 token
（序列长 3K），四路嵌入（回报/共享视觉或状态特征/动作/时间步）+ ACT 风格因果
Transformer 解码器（MHA+FFN+LayerNorm、pre-norm、Xavier 初始化），**只在动作位置**
用 MSE 回归。动作槽填 `a_{t-1}` 而非 `a_t`（配合因果掩码杜绝平凡复制，已对照实验
验证防泄漏严格成立）。配置分离在 `algos/dt/dt_push_cube.yaml`。

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
# 训练（状态路线快速验证 / 视觉路线 GPU）
OMP_NUM_THREADS=2 python algos/dt/train_dt.py --obs-type state \
    --max-steps 5000 --batch-size 128 --device cpu --eval-randomize-start
OMP_NUM_THREADS=4 python algos/dt/train_dt.py --obs-type vision \
    --max-steps 20000 --batch-size 128 --device cuda
# 目标回报条件的自回归评估（支持单轨迹）
python algos/dt/eval_dt.py --ckpt <final_model.pt> --episodes 30 \
    --target-return 8 --randomize-start --record-trace --out dt_eval.json
```

实现细节与验证见 [`docs/DT实现与调优报告.md`](docs/DT实现与调优报告.md)。

**初步结果**：GPU（RTX A6000）训练 2 万步，状态路线 + 目标回报标定（target=8）
达 **47% 成功率**（100 回合随机起点，平均奖励 +4.10），评估 JSON 见
`outputs/dt/final_eval/dt_state_best.json`。目标回报对 DT 性能影响显著
（扫 3/5/8/11/14 得 17%/43%/50%/10%/3%），评估时务必标定。
排查修复了评估动作槽填错与注意力全屏蔽行 NaN 两个关键 bug，均已记录在实现报告中。

### 9.1 DT 调优与离线算法横向对比

在完整超参搜索（序列长度 10–30、层数 2–4、隐藏维度、数据配比、目标回报）与
工程优化（动作归一化、预训练编码器冻结微调、最优权重自动保存、视觉采样向量化）后，
用**完全相同的评估标准**（随机起点 ±3cm、seed=0、100 回合）统一复评 IQL 与 DT：

| 算法/配置 | 观测 | 目标回报 | 成功率 | 平均奖励 |
|---|---|---|---|---|
| IQL-expert | state | - | **55%** | +5.078 |
| DT-状态mix20调优 | state | 8 | **55%** | +5.334 |
| DT-状态baseline | state | 8 | 47% | +4.098 |
| DT-视觉baseline | vision | 7 | 18% | +1.108 |
| DT-视觉冻结微调 | vision | 8 | 11% | +0.229 |

**DT 状态路线调优后达 55%，追平 IQL**，平均奖励略高且具备回报条件泛化能力。
目标回报标定极其关键（状态 baseline 扫 4–11 得 22%/45%/35%/15%/52%/40%/30%/10%）。
关键发现：① 小数据下纯专家/DT 大容量会过拟合（MSE→1e-5 但成功率崩塌），混合数据
缓解；② 预训练视觉编码器"冻结有用、微调有害"；③ 训练内评估目标需与标定值一致，
否则严重低估（target=11 时仅 0–20%，实际 target=8 达 47–52%）。70% 目标未达成，
根因是离线数据规模有限。详见
[`docs/DT实现与调优报告.md`](docs/DT实现与调优报告.md)，
对比脚本 `scripts/compare_offline.py`、曲线脚本 `scripts/plot_offline_curves.py`。

---

## 10. 统一策略接口与全算法封装

项目内 6 类算法（ACT / BC / 状态 PPO / 视觉 PPO / IQL / DT）原有入口各不相同，
本轮用抽象基类 + 适配器模式统一对外接口，让所有算法"同一套调用方式"。

**BasePolicy**（`common/base_policy.py`）强制五个方法：`train()` / `predict(state)` /
`save(path)` / `load(path)` / `eval(env, n_episodes)`。`predict` 统一接收环境原始观测、
输出环境原生动作（内部完成预处理与反归一化）；`eval` 统一返回 `EvalMetrics`
（成功率/奖励/步数，字段完全一致，可直接横向对比）。有状态策略（DT 滚动上下文、
ACT 动作分块、PPO 帧栈）通过 `reset()` 在回合间清理状态。

**适配器**（`common/adapters/`）为 6 个算法各提供薄封装，不改动任何原算法入口；
重依赖（LeRobot / SB3）延迟导入，避免环境冲突。**工厂** `common.registry.make_policy(algo, ckpt)`
按算法名创建策略。

所有算法用同一条命令评估：

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
python scripts/eval_unified.py --algo iql --ckpt <path.pt> \
    --episodes 100 --randomize-start --out eval.json
python scripts/eval_unified.py --algo dt --ckpt <path.pt> \
    --target-return 8 --episodes 100 --randomize-start
python scripts/eval_unified.py --algo ppo --ckpt <path.zip> --episodes 30
```

**统一配置**：`configs/policies/` 下每算法一份 yaml（`model`/`data`/`train`/`eval` 分层），
`common/config.py` 支持占位符展开与点路径覆盖。**公共工具**：
`common/eval_utils.py`（评估口径）、`common/logger.py`（统一 `history.json` 日志）、
`common/visualization.py`（统一画图）、已有的 `common/vision_encoder.py`。

单元测试 14 项通过（接口强制/配置/工厂/各适配器 predict）；端到端统一 CLI 已验证
IQL/DT/PPO 输出格式一致。设计详见
[`docs/统一策略接口与公共工具设计.md`](docs/统一策略接口与公共工具设计.md)。

---

## 11. 后续规划

在同一数据集与评估协议下继续扩展策略谱系，保证横向可比：

- **强化学习微调**：用 SAC/TD3 在模仿策略基础上在线微调，突破模仿学习上限。
- ~~**离线 RL**：用 IQL 利用次优轨迹，缓解分布偏移。~~ IQL 已实现（见第 8 节，55%）；CQL 待扩展。
- **世界模型**：学习 PushCube 动力学模型，用模型预测辅助长时程规划。
- **Diffusion Policy**：对比其在多峰动作分布建模上相对 ACT（CVAE）的优劣。
- **数据扩展**：扩展采集管线至 200+ 条，验证数据量-性能曲线是否继续上升。

踩坑记录与待优化点详见 [`docs/项目复盘踩坑记录.md`](docs/项目复盘踩坑记录.md)。

---

## 附录：仓库结构与文档索引

### 目录树

```
embodied-policy-zoo/
├── algos/                        # 算法实现（ppo/ 状态 + 视觉，后续 dt/iql）
│   └── ppo/                      # train_state_ppo / train_rgb_ppo / train_vision_ppo / guided_reward
├── configs/                      # 训练配置（占位符路径，可直接复现）
│   ├── act_push_cube/            # 主配置 + ablation/ + ablations/ 分组
│   └── README.md
├── utils/                        # 评估 / 录屏 / 日志工具
├── envs/                         # 环境适配层（路径解析 + 跨仓对接说明）
├── scripts/                      # 一键入口 run.py 及各训练/评估/绘图/录制脚本
├── results/
│   ├── logs/                     # 训练日志
│   ├── metrics/                  # 指标 JSON、量化表、曲线图
│   └── README.md                 # 结果归档索引与实验条件说明
├── assets/
│   ├── videos/                   # 演示视频
│   ├── figures/                  # 关键帧与预览图
│   └── README.md
├── docs/                         # 深度技术报告
├── requirements.txt              # 依赖清单（基于 lerobot v0.7.0）
└── README.md
```

### 文档索引

| 文档 | 内容 |
|---|---|
| `docs/项目交接文档.md` | 工作交接文档（完整上下文入口） |
| `docs/阶段总结.md` | v1.0.0 阶段交付物与核心结论沉淀 |
| `docs/复现指南.md` | 从零复现全部核心实验（环境 / 命令 / 预期结果） |
| `docs/算法说明-ACT.md` | ACT 原理 / 超参表 / 调参建议 / 复现命令 |
| `docs/算法说明-BC.md` | BC 基线（ACT 净增益对照）说明 |
| `docs/算法说明-IQL.md` | IQL 原理 / 数值稳定三件套 / τ 调参建议 |
| `docs/算法说明-DT.md` | DT 原理 / target_return 标定方法 / 复现命令 |
| `docs/算法说明-PPO.md` | PPO 状态/视觉双路线说明与工程避坑 |
| `docs/统一策略接口与公共工具设计.md` | BasePolicy 抽象基类 / 适配器 / 公共工具设计 |
| `docs/ACT适配与踩坑指南.md` | 数据规范 / 环境接入 / 五个坑 / 超参数速查 |
| `docs/ACT调优与失败分析.md` | 基线建立 / 失败归因 / 14 组消融 / 数据扩展 |
| `docs/ACT动作分块消融报告.md` | chunk 全量消融（4~50，最优 40 → 60%） |
| `docs/ACT与BC定量对比报告.md` | ACT vs BC 控制变量对比（50 固定种子 + 动作 MSE） |
| `docs/IQL实现与调参报告.md` | IQL 原理/实现/调参/τ 消融（expert-only 55%） |
| `docs/DT实现与调优报告.md` | DT 原理/实现/调优/IQL 横向对比（追平 55%） |
| `docs/SB3环境搭建与闭环验证.md` | 环境合规 / SB3 适配 / 随机基线 / 最小闭环 |
| `docs/状态PPO训练报告.md` | 状态 PPO 训练/调优/推理可视化 |
| `docs/视觉PPO训练报告.md` | 视觉 PPO 200 万步全量训练与 checkpoint 取优（43.7%） |
| `docs/在线强化学习使用指南.md` | 在线 RL 使用指南（原理 / 快速上手 / 避坑） |
| `docs/视觉观测管线工程化报告.md` | 两档离屏渲染 / 几何代理 482fps / 环境解耦 |
| `docs/GPU加速可用性纠正与修复.md` | torch cu132→cu124 修复（CPU→GPU 35 倍提速） |
| `docs/统一基准对比报告.md` | 统一协议 / 三维度对比 / IL vs RL 结论分析 |
| `docs/泛化性测试实验报告.md` | 50 个统一随机场景的泛化性测试 |
| `docs/数据量消融实验报告.md` | 数据量消融（20/40/63 条） |
| `docs/帧堆叠消融实验报告.md` | 帧堆叠时序上下文消融（k=1/2/4） |
| `docs/项目复盘踩坑记录.md` | 项目复盘与后续铺垫 |
| `docs/演示素材索引.md` | 演示视频与训练曲线图表索引 |

---

**版本**：`v1.0.0-policy-zoo-complete`（策略算法库阶段完成：五类算法统一接口、
三套件对比基准、消融体系与全中文文档，见 [`docs/阶段总结.md`](docs/阶段总结.md)）。


## 代码质量与测试

- 格式：Python 源码统一用 `black`（行宽 88）格式化；`isort` 使用 black profile，
  但含 `sys.path` 注入或显式导入顺序依赖的入口脚本会跳过，以免破坏环境注册副作用。
- 测试：在对应 conda 环境、仓库根目录执行 `pytest` 一键运行（配置见 `pytest.ini`）。
  覆盖环境重置/步进/观测维度、数据集读取与批次格式、模型前向与多步想象。
- 开发工具版本见 `requirements-dev.txt`；许可证见 `LICENSE`（MIT）。
