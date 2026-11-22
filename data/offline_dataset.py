# -*- coding: utf-8 -*-
"""混合质量离线数据集一键加载接口。

数据集由 scripts/build_offline_dataset.py 生成，单文件 HDF5 按质量分三组：
  expert (50) / medium (100) / random (50)

典型用法
--------
    from data.offline_dataset import load_dataset
    ds = load_dataset()                        # 全部三类
    ds = load_dataset(qualities=["expert"])    # 只要专家数据

    # 遍历轨迹（每条是 dict: images/actions/rewards/dones/states/quality/source）
    for traj in ds.trajectories:
        imgs = traj["images"] / 255.0           # (T,84,84,3) float32 [0,1]
        acts = traj["actions"]                  # (T,4) float32 [-1,1]
        ...

    # 拿扁平化数组（供 torch Dataset / IQL 训练）
    images, actions, rewards, dones = ds.flat(qualities=["expert", "medium"])
"""
import json
from pathlib import Path

import h5py
import numpy as np

DATA = Path(__file__).resolve().parent
HDF5 = DATA / "offline_pushcube.hdf5"
META = DATA / "offline_dataset_meta.json"


class OfflineDataset:
    """混合质量离线数据集，按轨迹组织，提供扁平化视图。"""

    def __init__(self, qualities=None, normalize_images=False):
        self.normalize_images = normalize_images
        qualities = qualities or ["expert", "medium", "random"]
        self.trajectories = []
        with h5py.File(HDF5, "r") as f:
            for q in qualities:
                g = f[q]
                lengths = g["episode_lengths"][:]
                images = g["images"][:]
                actions = g["actions"][:]
                rewards = g["rewards"][:]
                dones = g["dones"][:]
                states = g["states"][:]
                s = 0
                for length in lengths:
                    length = int(length)
                    e = s + length
                    im = images[s:e].astype(np.float32) / 255.0 if normalize_images \
                        else images[s:e]   # (T,84,84,3) uint8/float32
                    self.trajectories.append({
                        "images": im, "actions": actions[s:e],
                        "rewards": rewards[s:e], "dones": dones[s:e],
                        "states": states[s:e], "quality": q,
                        "source": g.attrs.get("source", q),
                    })
                    s = e

    def flat(self, qualities=None):
        """返回拼接后的扁平数组 (N,...)，qualities 为 None 时全部。"""
        qs = qualities
        trajs = [t for t in self.trajectories if qs is None or t["quality"] in qs]
        images = np.concatenate([t["images"] for t in trajs], axis=0)
        actions = np.concatenate([t["actions"] for t in trajs], axis=0)
        rewards = np.concatenate([t["rewards"] for t in trajs], axis=0)
        dones = np.concatenate([t["dones"] for t in trajs], axis=0)
        states = np.concatenate([t["states"] for t in trajs], axis=0)
        return images, actions, rewards, dones, states

    def stats(self):
        out = {}
        for t in self.trajectories:
            q = t["quality"]
            d = out.setdefault(q, {"n_traj": 0, "n_steps": 0, "reward": 0.0})
            d["n_traj"] += 1
            d["n_steps"] += len(t["actions"])
            d["reward"] += float(t["rewards"].sum())
        for d in out.values():
            d["mean_return"] = round(d["reward"] / max(d["n_traj"], 1), 4)
            del d["reward"]
        return out

    def __len__(self):
        return len(self.trajectories)


def load_dataset(qualities=None, normalize_images=False):
    """一键加载。qualities 可选 ['expert','medium','random'] 子集。"""
    if not HDF5.is_file():
        raise FileNotFoundError(
            "数据集不存在: %s\n先运行 python scripts/build_offline_dataset.py" % HDF5)
    return OfflineDataset(qualities=qualities, normalize_images=normalize_images)


def load_meta():
    return json.loads(META.read_text(encoding="utf-8"))


if __name__ == "__main__":
    ds = load_dataset()
    print("trajectories:", len(ds))
    print("stats:", json.dumps(ds.stats(), ensure_ascii=False, indent=2))
