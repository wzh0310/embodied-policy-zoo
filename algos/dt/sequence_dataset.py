# -*- coding: utf-8 -*-
"""Decision Transformer 序列数据加载器（惰性采样，显存/内存友好）。

把混合质量离线数据集（按回合组织的 HDF5）转换为 DT 专用的序列格式：
按回合切分，每条样本是长度 K 的连续片段，特征三元组：
  return_to_go (K,1) / state (K,3,84,84) 或 (K,13) / action (K,4)
并附带 timesteps (K,) 与 mask (K,)（不足 K 的回合左侧 padding，mask=0）。

关键约束（与 docs/DT实现与调优报告.md 一一对应）：
  1) 序列片段不跨回合——回合边界是独立初始状态，拼接会引入伪时间转移。
  2) RTG 从每回合真实奖励反向累加：RTG[t] = Σ_{t'>=t} r_t'（无折扣，与 DT 原论文一致）。
  3) 图像归一化与训练侧一致（uint8 /255 -> float32 [0,1]），状态保持 float32。
  4) 时间步嵌入索引 = 该步在回合内的位置 t（配合可学习 nn.Embedding）。

内存设计：视觉序列若全部物化为 float32 需 ~8GB（4727×20×84×84×3×4），
故采用**惰性采样**——episodes 里只存 uint8 原图，__getitem__/sample_batch 时才
切片并归一化到 float32 [0,1]（NHWC）。状态路线数据小，可直接物化。

用法
----
    from algos.dt.sequence_dataset import DTSequenceDataset
    ds = DTSequenceDataset(K=20, obs_type="vision")
    print(ds.stats())
    batch = ds.sample_batch(16)
    # batch = {"states":(16,K,3,84,84), "actions":(16,K,4),
    #          "rtg":(16,K,1), "timesteps":(16,K), "mask":(16,K)}
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.offline_dataset import load_dataset  # noqa: E402

DEFAULT_QUALITIES = ["expert", "medium", "random"]


def compute_rtg(rewards, gamma=1.0):
    """反向累计未来回报：RTG[t] = r_t + γ·RTG[t+1]，RTG[T]=0。

    Args:
        rewards: (T,) 奖励序列
        gamma: 折扣因子，默认 1.0（无折扣，DT 原论文设定）
    Returns:
        (T,) float32 的 return-to-go
    """
    r = np.asarray(rewards, dtype=np.float32)
    t = len(r)
    rtg = np.zeros(t, dtype=np.float32)
    acc = 0.0
    for i in range(t - 1, -1, -1):
        acc = float(r[i]) + gamma * acc
        rtg[i] = acc
    return rtg


class DTSequenceDataset:
    """DT 序列数据集：预建片段索引，惰性采样，支持视觉/状态两种观测。"""

    def __init__(
        self,
        K=20,
        obs_type="vision",
        gamma=1.0,
        qualities=None,
        pad_short=True,
        seed=0,
        data_path=None,
    ):
        self.K = int(K)
        self.obs_type = obs_type
        self.gamma = gamma
        self.qualities = list(qualities or DEFAULT_QUALITIES)
        self.pad_short = pad_short
        self.data_path = data_path
        self.rng = np.random.default_rng(seed)

        # 每条回合预处理后存入 list，索引 (回合id, 起点t0) -> 一个片段
        self.episodes = []
        self.index = []  # list of (episode_idx, start_t0)
        self._build()
        self._quality_seq = [self.episodes[e]["quality"] for e, _ in self.index]
        # 统计用途的 RTG 值（不物化全部序列，只收集每个时刻的 RTG 标量和 mask）
        self._rtg_values = (
            np.concatenate([ep["rtg"] for ep in self.episodes])
            if self.episodes
            else np.zeros(1)
        )

    def _build(self):
        ds = load_dataset(qualities=self.qualities, path=self.data_path)
        for t in ds.trajectories:
            key = "images" if self.obs_type == "vision" else "states"
            obs = np.asarray(t[key])
            # 本次优化：视觉帧在构建时一次性转 float32 [0,1] 缓存。
            # 原惰性方案每步 sample_batch 都要为 128×K×84×84×3 重复分配并 /255，
            # 单核 Python 循环成为瓶颈（并行时尤其明显）。预缓存约 1GB，250GB 内存
            # 完全可容纳，采样只需切片拷贝，显著加速视觉训练。
            if self.obs_type == "vision":
                obs = obs.astype(np.float32) / 255.0
            else:
                obs = obs.astype(np.float32)
            acts = np.asarray(t["actions"], dtype=np.float32)  # (T,4)
            rtg = compute_rtg(t["rewards"], self.gamma)  # (T,)
            length = len(acts)
            ep = dict(obs=obs, acts=acts, rtg=rtg, length=length, quality=t["quality"])
            ep_idx = len(self.episodes)
            self.episodes.append(ep)

            if length >= self.K:
                for t0 in range(0, length - self.K + 1):
                    self.index.append((ep_idx, t0))
            elif self.pad_short:
                self.index.append((ep_idx, length))  # start_t0==length -> padding 模式

    def __len__(self):
        return len(self.index)

    def _fetch(self, i):
        """取第 i 个片段，返回未 batch 堆叠的 (states, actions, rtg, t, mask)。"""
        ep_idx, t0 = self.index[i]
        ep = self.episodes[ep_idx]
        L, K = ep["length"], self.K
        if self.obs_type == "vision":
            states = np.zeros((K, 84, 84, 3), dtype=np.float32)
        else:
            states = np.zeros((K, ep["obs"].shape[1]), dtype=np.float32)
        actions = np.zeros((K, 4), dtype=np.float32)
        rtg = np.zeros((K, 1), dtype=np.float32)
        tarr = np.zeros(K, dtype=np.int64)
        mask = np.zeros(K, dtype=np.float32)

        if L >= K:
            sl = slice(t0, t0 + K)
            src = ep["obs"][sl]
            # 视觉帧在 _build 已转 float32 [0,1]，这里直接拷贝
            states[:] = src
            actions[:] = ep["acts"][sl]
            rtg[:, 0] = ep["rtg"][sl]
            tarr[:] = np.arange(t0, t0 + K)
            mask[:] = 1.0
        else:
            pad = K - L
            src = ep["obs"]
            states[pad:] = src
            actions[pad:] = ep["acts"]
            rtg[pad:, 0] = ep["rtg"]
            tarr[pad:] = np.arange(L)
            mask[pad:] = 1.0
        return states, actions, rtg, tarr, mask

    def __getitem__(self, i):
        s, a, r, t, m = self._fetch(i)
        return {"states": s, "actions": a, "rtg": r, "timesteps": t, "mask": m}

    def sample_batch(self, batch_size):
        """向量化批量采样：预分配 batch 缓冲，逐样本切片写入。

        本次优化：原实现为每个样本调用 _fetch 分配临时数组再 np.stack，
        视觉 (20,84,84,3) 的 128 次分配+堆叠是主要瓶颈。这里一次分配、
        原地填充，避免大量临时对象与 stack 拷贝。
        """
        idx = self.rng.integers(0, len(self), size=batch_size)
        K = self.K
        if self.obs_type == "vision":
            states = np.zeros((batch_size, K, 84, 84, 3), dtype=np.float32)
        else:
            states = np.zeros(
                (batch_size, K, self.episodes[0]["obs"].shape[1]), dtype=np.float32
            )
        actions = np.zeros((batch_size, K, 4), dtype=np.float32)
        rtg = np.zeros((batch_size, K, 1), dtype=np.float32)
        tarr = np.zeros((batch_size, K), dtype=np.int64)
        mask = np.ones((batch_size, K), dtype=np.float32)
        arange_K = np.arange(K)
        for j, i in enumerate(idx):
            ep_idx, t0 = self.index[int(i)]
            ep = self.episodes[ep_idx]
            L = ep["length"]
            if L >= K:
                sl = slice(t0, t0 + K)
                states[j] = ep["obs"][sl]
                actions[j] = ep["acts"][sl]
                rtg[j, :, 0] = ep["rtg"][sl]
                tarr[j] = arange_K + t0
            else:
                pad = K - L
                states[j, pad:] = ep["obs"]
                actions[j, pad:] = ep["acts"]
                rtg[j, pad:, 0] = ep["rtg"]
                tarr[j, pad:] = np.arange(L)
                mask[j, :pad] = 0.0
        return {
            "states": states,
            "actions": actions,
            "rtg": rtg,
            "timesteps": tarr,
            "mask": mask,
        }

    def stats(self):
        return {
            "n_sequences": len(self),
            "n_episodes": len(self.episodes),
            "K": self.K,
            "obs_type": self.obs_type,
            "gamma": self.gamma,
            "state_shape": [84, 84, 3] if self.obs_type == "vision" else [13],
            "rtg_mean": round(float(self._rtg_values.mean()), 4),
            "rtg_min": round(float(self._rtg_values.min()), 4),
            "rtg_max": round(float(self._rtg_values.max()), 4),
            "quality_sequences": dict(Counter(self._quality_seq)),
        }
