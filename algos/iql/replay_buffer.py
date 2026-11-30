# -*- coding: utf-8 -*-
"""离线数据集 batch 采样器（纯离线，训练过程零环境交互）。

从 data/offline_pushcube.hdf5 读取混合质量轨迹，按轨迹边界构造 (s,a,r,s',done)
转移——每条轨迹最后一步的 s' 用自身占位并置 done=1，避免跨轨迹拼接出错误的
bootstrap 目标。支持按质量分层采样（expert/medium/random）与 obs_type 切换。

用法
----
    buf = OfflineReplayBuffer(obs_type="vision")
    batch = buf.sample(256)   # dict: obs/action/reward/next_obs/done (numpy)
"""

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from data.offline_dataset import load_dataset  # noqa: E402

DEFAULT_QUALITIES = ["expert", "medium", "random"]


class OfflineReplayBuffer:
    """把离线轨迹展平为转移集合，提供均匀随机 batch 采样。"""

    def __init__(self, obs_type="vision", qualities=None, seed=0, data_path=None):
        self.obs_type = obs_type
        self.qualities = list(qualities or DEFAULT_QUALITIES)
        self.data_path = data_path
        self.rng = np.random.default_rng(seed)
        self.obs, self.actions, self.rewards, self.next_obs, self.dones = self._build()
        # 视觉图像预先归一化到 [0,1] float32（NHWC）；状态原样 float32
        if self.obs_type == "vision":
            self.obs = self.obs.astype(np.float32) / 255.0
            self.next_obs = self.next_obs.astype(np.float32) / 255.0
        else:
            self.obs = self.obs.astype(np.float32)
            self.next_obs = self.next_obs.astype(np.float32)
        self.actions = self.actions.astype(np.float32)
        self.rewards = self.rewards.astype(np.float32)
        self.dones = self.dones.astype(np.float32)

    def _build(self):
        ds = load_dataset(qualities=self.qualities, path=self.data_path)
        obs_list, act_list, rew_list, next_list, done_list = [], [], [], [], []
        for t in ds.trajectories:
            key = "images" if self.obs_type == "vision" else "states"
            o = np.asarray(t[key])
            a = np.asarray(t["actions"], dtype=np.float32)
            r = np.asarray(t["rewards"], dtype=np.float32)
            d = np.asarray(t["dones"], dtype=bool)
            n = len(a)
            for i in range(n):
                obs_list.append(o[i])
                act_list.append(a[i])
                rew_list.append(r[i])
                # 下一状态：同轨迹内的下一步；末步用自身占位 + done=1
                if i + 1 < n:
                    next_list.append(o[i + 1])
                    done_list.append(0.0)
                else:
                    next_list.append(o[i])
                    done_list.append(1.0)
        stack = np.stack
        return (
            stack(obs_list),
            stack(act_list),
            stack(rew_list),
            stack(next_list),
            np.asarray(done_list, dtype=np.float32),
        )

    def __len__(self):
        return len(self.actions)

    def sample(self, batch_size):
        idx = self.rng.integers(0, len(self), size=batch_size)
        return {
            "obs": self.obs[idx],
            "action": self.actions[idx],
            "reward": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "done": self.dones[idx],
        }

    def stats(self):
        return {
            "n_transitions": len(self),
            "obs_type": self.obs_type,
            "qualities": self.qualities,
            "obs_shape": list(self.obs.shape[1:]),
            "action_mean": self.actions.mean(axis=0).round(4).tolist(),
            "reward_mean": round(float(self.rewards.mean()), 4),
            "done_rate": round(float(self.dones.mean()), 4),
        }
