# 一键接入 mujoco-studio-lab 自定义环境

> 目标：消除「每个项目都要重新搭环境」的割裂感。本仓不复制环境代码，通过兄弟仓库引用即可完成
> `PushCube-v0` 的注册、冒烟验证与训练接入；全程不写容器内绝对路径。

## 1. 目录约定

两个仓库同级放置（推荐），或用 `STUDIO_LAB_ROOT` 显式指定：

```
<workspace>/
├── mujoco-studio-lab/     # 上游：MJCF 场景、Gym/LeRobot 环境、采集脚本
└── embodied-policy-zoo/   # 本仓库：策略训练与评估
```

`envs/paths.py` 已封装路径解析：默认 `REPO.parent / "mujoco-studio-lab"`，可用环境变量覆盖。

```bash
git clone https://github.com/wzh0310/mujoco-studio-lab ../mujoco-studio-lab
export STUDIO_LAB_ROOT=$(cd ../mujoco-studio-lab && pwd)
```

## 2. 环境依赖（按职责分层，不重复安装）

| 用途 | conda 环境 | 说明 |
|---|---|---|
| 环境定义 / 专家采集 | `mujoco` | MJCF、EGL 离屏渲染、采集脚本 |
| 策略训练 / 评估（本仓） | `lerobot` | LeRobot 0.7.0、PyTorch 2.6.0+cu124、SB3；已含 gymnasium / mujoco |
| 世界模型 / VLA | `vla` | 见 `vla-world-model-lab`，本仓无需安装 |

`pushcube-envs` 包由上游 `pyproject.toml` 定义，`pip install -e` 后通过 Gymnasium entry point
自动注册 `PushCube-v0`；不安装时也可由本脚本注入源码路径完成注册（见下）。

## 3. 一键接入（三步）

在**本仓库根目录、`lerobot` 环境**执行：

```bash
# 步骤 1：只解析路径、打印将执行的动作（不改环境）
python scripts/connect_studio_env.py --dry-run

# 步骤 2：源码路径注册 + 冒烟验证（默认方式，不修改 conda 环境）
python scripts/connect_studio_env.py --episodes 2

# 步骤 2'（可选）：editable 安装，使 gym.make 在其他脚本里也能直接解析
python scripts/connect_studio_env.py --install
```

预期输出（节选）：

```
[link] studio root: /.../mujoco-studio-lab
[link] env id     : PushCube-v0
[link] register mode: source-path-injected
{
  "env_id": "PushCube-v0",
  "gym_registered": true,
  "obs_mode": "both",
  "obs_shapes": {"image": [224, 224, 3], "state": [13]},
  "action_shape": [4],
  "success_criterion": "cube center to target < 0.03 m",
  "status": "OK"
}
[link] report written: results/metrics/STUDIO_ENV_LINK.json
```

机器可读报告落在 `results/metrics/STUDIO_ENV_LINK.json`，记录注册方式、观测 / 动作形状、
随机策略回合与 EGL 配置，可直接用于复现核查。

## 4. 接入训练

环境接通后，复用本仓一键入口（配置里的路径占位符由 `envs/paths.py` 展开）：

```bash
python train.py --dry-run                                  # 校验命令链
python scripts/run.py train --algo act \
    --config configs/act_push_cube/act_full_train.yaml --steps 4000
python scripts/run.py eval --checkpoint <checkpoint 绝对路径> \
    --out results/metrics/linked_eval.json
```

数据与场景全部来自上游 `mujoco-studio-lab`（LeRobot 数据集 `data/push_cube_demos/`），
本仓只消费、不复制。统一口径见主 README「2.4 技术链路」。

## 5. 避坑清单

1. **EGL 死锁**：离屏渲染环境变量必须在导入 `mujoco` 前设置；脚本已在文件顶部 `os.environ.setdefault`，
   不要把它挪到 import 之后。
2. **导入顺序**：父进程先 `render()` 建立 GL 上下文后，`SubprocVecEnv(fork)` 子进程再渲染会死锁；
   向量化验证须在渲染前完成（见 `scripts/verify_sb3_env.py`）。
3. **`pushcube_envs` vs `envs`**：上游发布包名为 `pushcube_envs`（映射到 `envs/` 源码），
   避免与本仓通用 `envs/` 目录冲突；`--install` 后按包名导入，默认模式按源码路径注入。
4. **动作二次反归一化**：checkpoint 自带 postprocessor，推理端不得再次反归一化（见复盘文档）。
5. **成功判据**：四仓统一为立方体中心距目标 < 0.03 m，评估脚本不再各自设阈值。

## 6. 关联文档

- 上游环境接口：`mujoco-studio-lab` README 4.4 环境接口定义 / 4.5 数据集格式
- 本仓环境适配：`docs/SB3环境搭建与闭环验证.md`、`docs/ACT适配与踩坑指南.md`
- 跨仓数据链路：`vla-world-model-lab/docs/跨仓数据集格式兼容说明.md`
- 复现总入口：`docs/复现指南.md`
