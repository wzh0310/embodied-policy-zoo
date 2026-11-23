# SB3 环境搭建与闭环验证

> 合并「环境标准化与 RL 最小闭环验证」与「SB3 依赖安装与环境适配验证」两份文档。
> 目标：搭建强化学习训练基座，验证标准化后的 `PushCube-v0` 与 Stable-Baselines3
> 的兼容性，为 PPO 等在线 RL 训练提供可复现的并行采样与基线。

---

## 1. 环境合规性改造（Gymnasium API）

标准化环境来自兄弟仓库 `mujoco-studio-lab`，以 `pip install -e .` 开发模式安装为
`pushcube-envs` 包，本仓直接 `import pushcube_envs` 引用（`gym.make("PushCube-v0")`），
环境与算法分仓解耦，不重复搬运代码。

| 方法 | 实现 |
|---|---|
| `seed(seed)` / `reset(seed=...)` | 双播种方式支持 |
| `render()` | `rgb_array` / `human` 双模式（headless 下安全降级） |
| `close()` | 释放离屏渲染器，无资源泄漏 |
| `reset()/step()` | 标准 5 元组 `(obs, reward, terminated, truncated, info)` |

空间定义：动作 `Box(4,)` float32 `[dx,dy,dz,gripper]`（±0.02m + gripper∈[0,1]，
与模仿学习完全一致）；观测按 `obs_mode` 切换——`state` 为 `Box(13,)`、
`image` 为 `Box(224,224,3)` uint8、`both` 为 `spaces.Dict`。

`gymnasium.utils.env_checker.check_env()`：`state` 与 `both` 均 **PASS**。
唯一警告是 Gymnasium 1.4 弃用独立 `seed()` 方法的向后兼容提示，不影响合规。

---

## 2. SB3 依赖与安装

- 环境：`mujoco`（Python 3.12），与仿真环境同环境，避免跨环境依赖冲突；
  与模仿学习用的 `lerobot` 环境相互隔离。
- 安装：`pip install "stable-baselines3[extra]" opencv-python tensorboard`
- 验证版本：SB3 2.9.2 / gymnasium 1.4.0 / mujoco 4.0.1。
- 离屏渲染环境变量（容器无显示窗口）：
  `MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl`

---

## 3. 向量化环境适配与吞吐

`SubprocVecEnv` 封装 4 个并行 `PushCube-v0`（`start_method="fork"`），观测输出完全
符合 SB3 预期（obs `(4,13)` float32、rewards `(4,)`、dones `(4,)` bool）。

采样吞吐实测（同一种子序列保证公平）：

| 观测模式 | 单环境 (trans/s) | 4 并行 (trans/s) | 加速比 |
|---|---|---|---|
| `state`（纯 CPU，13 维） | 1559.4 | 3301.5 | **2.12×** |
| `both`（含 224×224 RGB 渲染） | 8.1 | 24.3 | **2.99×** |

含渲染场景 4 并行约 3 倍加速；低维 state 因单步极快、进程通信开销占比高，加速比略低。

---

## 4. 随机策略基线（10 回合）

固定种子、state 观测、动作合法区间均匀随机、每回合上限 50 步：

| 指标 | 数值 |
|---|---|
| 平均奖励 | **-3.1491 ± 0.0834** |
| 成功率 | **0% (0/10)** |
| 平均步数 | 50.00（全部走满截断） |

随机策略 0% 成功符合预期：立方体需定向推动才能进入 3cm 目标区。该基线给出 RL
训练的下界——任何有效策略都应在奖励与成功率上显著超过它。

---

## 5. PPO(MlpPolicy) 最小闭环

100 步 `predict → step`：累计奖励 -6.1341，动作落在合法区间（前三维 clip 到 ±0.02），
无报错。两个无害警告：

- SB3 建议动作空间归一化到 `[-1,1]`——本任务**刻意保留 ±0.02m 物理增量**以对齐
  模仿学习，不做改写；
- 当时镜像 torch（cu132）与驱动不匹配回退 CPU——本闭环只用 MLP/CPU，不影响验证
  （CUDA 问题已修复，见《GPU加速可用性纠正与修复》）。

---

## 6. 踩坑：EGL 上下文与 fork 死锁

- **现象**：父进程先调用 `env.render()` 生成 RGB 后再 `SubprocVecEnv(fork)`，
  子进程首次渲染卡死（父进程已建立 GL 上下文，fork 后子进程继承无效上下文）。
- **解决**：所有 `SubprocVecEnv` 的创建与 step 必须在父进程产生**任何** GL 上下文
  之前完成；把离屏渲染验证放到脚本**最后**（`verify_sb3_env.py` 已按此编排）。
- 确需渲染后再并行可改 `start_method="spawn"`（启动慢、需模块可 pickle）。

---

## 7. 产出与复现

| 文件 | 说明 |
|---|---|
| `scripts/verify_sb3_env.py` | 向量化适配 + 随机基线（一段式约 1 分钟） |
| `scripts/verify_sb3_ppo_closedloop.py` | SB3 二次验证 + PPO 100 步闭环 |
| `results/metrics/RANDOM_POLICY_BASELINE.json` / `SB3_PPO_SMOKE.json` | 基线数据 |

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
export MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl
cd embodied-policy-zoo
python scripts/verify_sb3_env.py
python scripts/verify_sb3_ppo_closedloop.py
```
