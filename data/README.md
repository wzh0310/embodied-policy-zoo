# data — 混合质量离线数据集

本目录存放用于离线 RL（IQL / Decision Transformer）的标准化数据集与加载接口。
数据集把三种质量层的轨迹统一为同一格式，模拟真实离线 RL 场景中"数据质量参差"的条件。

## 1. 数据来源与质量分层

| 质量层 | 条数 | 来源 | 成功率 | 说明 |
|---|---|---|---|---|
| expert | 50 | `mujoco-studio-lab/data/raw_demos_v3b.npz` | ~100% | 专家 mocap 演示，高质量 |
| medium | 100 | 视觉 PPO 180 万步 checkpoint 真实 rollout | ~40% | 中等质量，部分成功部分失败 |
| random | 50 | 均匀随机策略 rollout | 0% | 低质量，制造分布偏移 |

**真实性说明**：medium 与 random 轨迹均由环境真实 rollout 采集（脚本
`scripts/collect_offline_rollouts.py`），非合成或复制。视觉 PPO 中等轨迹此前未保存，
本数据集通过加载最优 checkpoint 重新采样得到。

**奖励口径**：medium/random 的 rewards 是环境 `step()` 原生奖励（完整稠密+稀疏项）；
expert 原始数据无 rewards 字段，从状态中的 cube-to-target 距离势重算近似奖励
（`-10·Δdist - 0.01 + 10·成功`），因状态不含 EE 坐标故省略 EE 接近项。
该近似在数据集元数据中明确标注 `reward_kind`。

## 2. 统一格式

每条轨迹字典字段：

| 字段 | 形状 | dtype | 说明 |
|---|---|---|---|
| `images` | (T,84,84,3) | uint8 | top_cam RGB 观测序列（低分辨率代理渲染，加载时可 /255 归一到 [0,1]） |
| `actions` | (T,4) | float32 | 动作序列，**已归一化到 [-1,1]** |
| `rewards` | (T,) | float32 | 每步奖励 |
| `dones` | (T,) | bool | 终止标记 |
| `states` | (T,13) | float32 | 低维状态（7 关节角 + 立方体 3 + 目标 3） |

动作归一化公式：`a_norm = 2·(a-low)/(high-low)-1`，其中 `low=[-0.02,-0.02,-0.02,0]`、
`high=[0.02,0.02,0.02,1]`。反归一化：`a = (a_norm+1)/2·(high-low)+low`。

## 3. 一键加载

```python
from data.offline_dataset import load_dataset, load_meta

ds = load_dataset()                              # 全部 200 条
ds = load_dataset(qualities=["expert", "medium"]) # 只加载高质量两层

# 遍历轨迹
for traj in ds.trajectories:
    imgs = traj["images"] / 255.0   # (T,84,84,3) float32 [0,1]
    acts = traj["actions"]          # (T,4) float32 [-1,1]
    ...

# 扁平化数组（供训练）
images, actions, rewards, dones, states = ds.flat()
print(ds.stats())       # 各层轨迹数/步数/平均回报
print(load_meta())      # 数据来源与预处理元数据
```

命令行自检：`python data/offline_dataset.py`（打印各质量层统计）。

## 4. 生成与复现

```bash
# 1) 采集 medium / random 原始轨迹（mujoco 环境，需 EGL）
python scripts/collect_offline_rollouts.py --kind medium --n 100 --seed-base 30000
python scripts/collect_offline_rollouts.py --kind random --n 50  --seed-base 40000

# 2) 整合为 HDF5（含专家数据奖励重算 + 动作归一化）
python scripts/build_offline_dataset.py

# 3) 自检加载
python data/offline_dataset.py
```

产物：
- `data/raw/medium_ppo_rollouts.npz`、`data/raw/random_ppo_rollouts.npz`：原始轨迹
- `data/offline_pushcube.hdf5`：标准化混合数据集（单文件，gzip 压缩）
- `data/offline_dataset_meta.json`：来源 / 预处理 / 统计元数据

## 5. 文件索引

| 文件 | 说明 |
|---|---|
| `offline_dataset.py` | 一键加载接口（`OfflineDataset` / `load_dataset`） |
| `offline_pushcube.hdf5` | 标准化混合数据集（运行脚本生成） |
| `offline_dataset_meta.json` | 数据集元数据 |
| `raw/` | 采集的原始 npz 轨迹（中间产物） |
