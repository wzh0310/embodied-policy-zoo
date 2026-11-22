# 在线强化学习使用指南

本指南覆盖 PushCube 任务上基于 Stable-Baselines3 的在线 PPO（状态输入 + 视觉输入），
与模仿学习共享同一环境、动作空间（末端笛卡尔增量 ±0.02m）与评估口径。
代码位于 `algos/ppo/`、评估工具位于 `utils/`，一键脚本位于 `scripts/`。

## 1. 算法原理

PPO（Proximal Policy Optimization）通过裁剪代理目标限制每次策略更新的幅度，
在保持样本复用（同批 rollout 多轮更新）的同时避免策略崩溃，是在线 RL 的稳妥基线。
本项目用 SB3 工业实现，核心工作在于环境适配、观测管线、奖励设计与实验分析，
而非重复实现算法。

| 维度 | 状态 PPO | 视觉 PPO |
|---|---|---|
| 策略网络 | `MlpPolicy` | `CnnPolicy` + `NatureCNN` |
| 观测 | 13 维低维状态（含立方体/目标精确坐标） | 84×84 灰度图 × 4 帧堆叠 = `(4,84,84)` |
| 感知方式 | 直接读取坐标，无需重建几何 | 从像素时序中隐式估计相对运动 |
| 训练成本 | 12.3 万步，headless CPU 可跑 | 约 200 万步，需 GPU（CPU 约 6fps → GPU 约 209fps） |
| 峰值 rollout 成功率 | 8% | 45% |
| 最优 checkpoint 复核 | 3%（200 回合随机采样） | 43.7%（180 万步，300 回合复核） |

**时序信息为何关键**：视觉策略的输入是固定 4 通道 CNN，本项目在通道数不变的前提下
做过独立历史帧数消融（k=1/2/4），泛化成功率 8% → 14% → 20% 单调上升，
说明单帧灰度图不足以稳定估计相对运动，策略高度依赖连续帧的位移线索。
详见 `docs/FRAME_STACK_ABLATION_REPORT.md`。

**目标未达成的事实**：70% 成功率目标两组 PPO 均未达到（视觉 PPO 实测 43.7%），
报告如实记录，未虚报达标步数。瓶颈是 ±0.02m 动作粒度与 3cm 成功半径的匹配，
而非学习范式本身。

## 2. 快速上手

### 2.1 环境依赖

```bash
# 在线 RL 训练环境（Python 3.12 / torch cu124 / stable-baselines3 / mujoco 4.x）
conda activate mujoco          # 或按 requirements.txt 配置
export STUDIO_LAB_ROOT=$(pwd)/../mujoco-studio-lab
```

### 2.2 最小连通性验证

```bash
python scripts/verify_sb3_env.py            # 向量化环境 + 随机策略基线
python scripts/verify_sb3_ppo_closedloop.py # PPO 最小训练闭环（100 步）
python scripts/verify_vision_pipeline.py    # 视觉观测管线 9 项检查
```

### 2.3 三步流程（训练 → 评估 → 录制）

```bash
# 训练（视觉 PPO，200 万步）
python algos/ppo/train_vision_ppo.py --total-timesteps 2000000

# 评估最优 checkpoint（50 回合）
python utils/evaluate_vision.py --model <model.zip> --episodes 50 --device cuda

# 录制双视角演示
python scripts/record_vision_ppo_demo.py --success-ids 5 7 --failure-ids 0 2 --device cuda
python scripts/compose_vision_demo.py --slow-factor 4.0
```

## 3. 训练命令

### 3.1 状态 PPO

```bash
# 默认 50 万步
python algos/ppo/train_state_ppo.py
# 指定步数与评估频率
python algos/ppo/train_state_ppo.py --total-timesteps 20000 --eval-freq 5000
```

默认超参：`n_steps=2048`、`learning_rate=3e-4`、`ent_coef=0.01`、`gamma=0.99`。
调优结论：基线 lr 3e-4 出现 value_loss 震荡，降至 1e-4 后 rollout 峰值约 7%。

### 3.2 视觉 PPO（推荐入口）

```bash
# 全量训练（默认 200 万步，每 10 万步一个 checkpoint）
python algos/ppo/train_vision_ppo.py
# 小批量冒烟验证
python algos/ppo/train_vision_ppo.py --total-timesteps 10000
```

默认超参：`CnnPolicy` + `NatureCNN`、4 帧堆叠、84×84 灰度、`learning_rate=2e-4`、
`n_steps=2048`、`batch_size=256`、`ent_coef=0.01`、`gamma=0.99`、
`policy_kwargs={'normalize_images': False}`。

**关键工程约束（勿删）**：

1. `normalize_images=False`：环境已做 CHW + [0,1] 归一化，关闭 SB3 自带 /255 与 HWC→CHW，避免重复预处理。
2. 先构造 PPO，再由 `learn` 内部触发 reset/render；构造前手动 reset 出图会导致 MuJoCo EGL 与 torch 卷积初始化冲突而段错误（软件 EGL 主机）。
3. 视觉 PPO 训练需限制 CPU 线程数，避免占满并发影响其他任务（见下方避坑指南）。

### 3.3 训练侧 wrapper（可选）

```python
from algos.ppo.vision_augmentation import VisionAugmentationWrapper
from algos.ppo.guided_reward import GuidedRewardWrapper
# 仅包裹训练环境，评估/推理不包裹，保证确定性
```

- `VisionAugmentationWrapper`：平移裁剪 + 亮度/噪声抖动，缓解视觉过拟合。
- `GuidedRewardWrapper`：两段式势能奖励，用于纯稀疏奖励不收敛时的兜底；
  但引导量级过大会使 value_loss 爆到 348~468，本项目的稳定配置最终弃用引导奖励。

## 4. 评估与泛化测试

```bash
# 固定场景评估（状态 PPO）
python utils/evaluate.py --model <final_model.zip> --episodes 50
# 随机采样评估（视觉 PPO）
python utils/evaluate_vision.py --model <model.zip> --episodes 300 --stochastic --device cuda

# 泛化测试：50 个统一随机场景，三组算法共用
bash scripts/run_generalization.sh
```

泛化测试协议：主种子 20261122 生成 50 个固定场景（立方体初始位置 ±3cm、
目标位置 ±5cm、光照/颜色轻微扰动），三组算法读取同一文件、同样 50 步上限、
同样 3cm 成功半径；每场景由 `scene_id` 派生固定种子保证可复现。
原始数据见 `results/metrics/generalization/`，报告见 `docs/GENERALIZATION_REPORT.md`。

## 5. 避坑指南（少走弯路）

1. **不要一开始就上高分辨率**：先用 84×84 灰度图 + 帧堆叠跑通收敛，验证算法逻辑后再升级 224×224 RGB。高分辨率会让训练速度下降 5~10 倍。
2. **不要用纯稀疏奖励训练视觉 RL**：纯稀疏奖励下视觉 PPO 几乎不可能收敛，必须保留稠密距离奖励做引导。
3. **不要自己从零实现 PPO**：SB3 的实现经工业界验证，稳定性与效率远高于手写版本；核心工作是环境适配、调参、实验分析，而非重复造轮子。
4. **注意训练时的算力开销**：视觉 RL 训练 CPU 占用较高，后台运行时限制线程数（如 `OMP_NUM_THREADS=4`），避免影响日常工作电脑使用。

## 6. 结果索引

| 内容 | 路径 |
|---|---|
| 三维度对比表 | `docs/COMPARISON_REPORT.md`、`results/metrics/COMPARISON_TABLE.json` |
| 泛化测试报告 | `docs/GENERALIZATION_REPORT.md` |
| 帧堆叠消融 | `docs/FRAME_STACK_ABLATION_REPORT.md` |
| 视觉 PPO 全量训练 | `docs/VISION_PPO_TRAINING_FULL.md` |
| 演示素材 | `docs/DEMO_AND_VISUALIZATION_REPORT.md` |
