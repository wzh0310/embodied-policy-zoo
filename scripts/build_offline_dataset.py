# -*- coding: utf-8 -*-
"""整合三类轨迹为标准化混合质量离线数据集 + 一键加载接口。

数据源（质量分层，贴合真实离线 RL 场景）
----------------------------------------
* expert : 50 条专家演示（raw_demos_v3b.npz，高质量，成功率 ~100%）
* medium : 100 条视觉 PPO checkpoint 真实 rollout（中等质量，成功率 ~40%）
* random : 50 条均匀随机策略 rollout（低质量，成功率 0%，制造分布偏移）

统一轨迹字典字段
----------------
  images   (T,84,84,3) uint8       RGB 观测序列（top_cam，统一低分辨率）
  actions  (T,4) float32           动作序列（归一化到 [-1,1]）
  rewards  (T,) float32            每步奖励
  dones    (T,) bool               终止标记
  states   (T,13) float32          低维状态（供 IQL 状态路线/诊断）
  quality  str                     质量分层标签
  source   str                     数据来源文件

奖励口径（诚实标注）
--------------------
* medium/random：环境 step 原生奖励（完整稠密+稀疏项）。
* expert：原始 npz 无 rewards 字段，从状态里的 cube-to-target 距离重算距离势
  塑形主项 r=-10*Δdist + 成功奖励(+10) - 时间惩罚(0.01)，EE 接近项因状态不含
  EE 坐标而忽略。这是**近似奖励**，在文档与数据集元数据中明确标注。

预处理
------
* 图像归一化到 [0,1]（存 float32，或保留 uint8 由加载器归一化，默认存 uint8 省空间）
* 动作归一化到 [-1,1]：2*(a-low)/(high-low)-1，low/high 取环境动作空间

输出
----
  data/offline_pushcube.hdf5   单文件 HDF5（按组存三类轨迹 + 元数据）
  data/offline_dataset_meta.json  数据统计与来源说明
  data/offline_dataset.py      一键加载接口（见同目录模块）

用法（mujoco 环境）:
    python scripts/build_offline_dataset.py
"""

import json
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils.actions import normalize_action  # noqa: E402

DATA = REPO / "data"
STUDIO_DATA = REPO.parent / "mujoco-studio-lab" / "data"

ACTION_LOW = np.array([-0.02, -0.02, -0.02, 0.0], dtype=np.float32)
ACTION_HIGH = np.array([0.02, 0.02, 0.02, 1.0], dtype=np.float32)
SUCCESS_RADIUS = 0.03
SUCCESS_BONUS = 10.0
K_DIST = 10.0
TIME_PENALTY = 0.01
TARGET_XY = np.array([0.82, -0.12], dtype=np.float32)


def norm_action(a):
    """物理动作 -> [-1,1]。"""
    return normalize_action(a, ACTION_LOW, ACTION_HIGH, clip=True)


def expert_rewards_from_states(states, lengths):
    """专家数据：从状态里的 cube-to-target 距离重算近似奖励。

    states 布局: [7 关节角, cube_xyz(3), target_xyz(3)]，cube 中心在索引 7:9。
    r = -K_DIST*Δdist - TIME_PENALTY + SUCCESS_BONUS(末步且 dist<radius)
    """
    cube_xy = states[:, 7:9]
    dist = np.linalg.norm(cube_xy - TARGET_XY[None], axis=1)
    rewards = np.zeros(len(dist), dtype=np.float32)
    for start, length in _episode_bounds(lengths):
        end = start + length
        seg = dist[start:end]
        for t in range(length):
            r = -TIME_PENALTY
            if t > 0:
                r -= K_DIST * float(seg[t] - seg[t - 1])
            if t == length - 1 and seg[t] < SUCCESS_RADIUS:
                r += SUCCESS_BONUS
            rewards[start + t] = r
    return rewards


def _episode_bounds(lengths):
    s = 0
    for length in lengths:
        yield s, int(length)
        s += int(length)


def downsample_images(images, size=(84, 84)):
    """专家原始 224×224 RGB 降采样到统一 84×84（cv2 INTER_AREA）。"""
    import cv2

    out = np.empty((len(images), size[0], size[1], 3), dtype=np.uint8)
    for i, im in enumerate(images):
        out[i] = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    return out


def load_expert():
    d = np.load(STUDIO_DATA / "raw_demos_v3b.npz", allow_pickle=True)
    lengths = d["episode_lengths"]
    rewards = expert_rewards_from_states(d["states"], lengths)
    dones = np.zeros(len(rewards), dtype=bool)
    for start, length in _episode_bounds(lengths):
        dones[start + length - 1] = True
    return {
        "images": downsample_images(d["images"]),
        "actions": d["actions"],
        "states": d["states"],
        "rewards": rewards,
        "dones": dones,
        "episode_lengths": lengths,
        "source": "raw_demos_v3b.npz (224->84 downsampled)",
        "reward_kind": "recomputed_from_state (approx)",
    }


def load_generated(kind):
    d = np.load(DATA / "raw" / ("%s_ppo_rollouts.npz" % kind), allow_pickle=True)
    return {
        "images": d["images"],
        "actions": d["actions"],
        "states": d["states"],
        "rewards": d["rewards"],
        "dones": d["dones"],
        "episode_lengths": d["episode_lengths"],
        "source": "%s_ppo_rollouts.npz" % kind,
        "reward_kind": "environment_native",
    }


def main():
    sources = [
        ("expert", load_expert()),
        ("medium", load_generated("medium")),
        ("random", load_generated("random")),
    ]

    out = DATA / "offline_pushcube.hdf5"
    meta = {
        "dataset": "offline_pushcube_mixed_quality",
        "observation": {
            "images": "uint8 84x84x3 top_cam proxy, normalize /255 on load; expert downsampled from 224x224",
            "states": "float32 13-d",
        },
        "action": {
            "raw": "4-d [dx,dy,dz,gripper]",
            "normalized": "[-1,1] via 2*(a-low)/(high-low)-1",
            "low": ACTION_LOW.tolist(),
            "high": ACTION_HIGH.tolist(),
        },
        "reward_policy": {
            "expert": "approx recomputed from cube-to-target distance potential",
            "medium/random": "environment native dense+sparse reward",
        },
        "groups": {},
    }

    with h5py.File(out, "w") as f:
        for quality, d in sources:
            g = f.create_group(quality)
            imgs = d["images"]
            acts = norm_action(d["actions"])
            g.create_dataset("images", data=imgs, compression="gzip")
            g.create_dataset("actions", data=acts, compression="gzip")
            g.create_dataset("rewards", data=d["rewards"].astype(np.float32))
            g.create_dataset("dones", data=d["dones"].astype(bool))
            g.create_dataset("states", data=d["states"].astype(np.float32))
            g.create_dataset("episode_lengths", data=d["episode_lengths"])
            g.attrs["source"] = d["source"]
            g.attrs["reward_kind"] = d["reward_kind"]
            n_traj = len(d["episode_lengths"])
            succ = float(d["rewards"].sum() > 0)  # 粗略指示，下面用真实统计覆盖
            meta["groups"][quality] = {
                "n_trajectories": n_traj,
                "n_steps": int(sum(d["episode_lengths"])),
                "source": d["source"],
                "reward_kind": d["reward_kind"],
                "mean_reward": round(float(np.mean(d["rewards"])), 4),
                "total_reward": round(float(np.sum(d["rewards"])), 4),
            }
    meta_path = DATA / "offline_dataset_meta.json"
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("DATASET ->", out, out.stat().st_size, "bytes")
    print(json.dumps(meta["groups"], ensure_ascii=False, indent=2))
    print("BUILD_DATASET_DONE")


if __name__ == "__main__":
    main()
