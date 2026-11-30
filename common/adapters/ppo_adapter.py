# -*- coding: utf-8 -*-
"""在线 PPO 适配器：包装 SB3 PPO（状态 MlpPolicy / 视觉 CnnPolicy+4 帧堆叠）。

观测口径（与训练严格一致）：
* 状态路线：13 维向量直接喂 SB3。
* 视觉路线：训练时环境输出 84x84 **灰度** CHW float32 [0,1]，经 VecFrameStack
  堆 4 帧成 (4,84,84)。统一观测 dict 给的是彩色 HWC [0,1]，proxy 场景三通道
  相等（本质灰度），因此 ITU-R 601 luma 转换可无损恢复训练灰度，再在适配器
  内部维护 4 帧 deque 堆叠；``reset()`` 清空并用首帧填满，回合边界不串扰。

SB3 的 predict 输出环境原生动作，无需反归一化。
"""

import sys as _sys
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from common import eval_utils
from common.base_policy import BasePolicy, EvalMetrics


def _repo_first(sys_module=None):
    """把仓库根移到 sys.path 最前。

    ``common.eval_utils`` 导入时会调用兄弟仓库的 ``setup_sys_path()``，把
    mujoco-studio-lab 插到 sys.path 前部；该仓库恰有同名 ``utils`` 包（缺
    evaluate.py），会遮蔽本仓库 utils 导致训练脚本导入失败。runpy 训练前
    必须把仓库根提到最前。
    """
    s = sys_module or _sys
    repo = str(Path(__file__).resolve().parents[2])
    while repo in s.path:
        s.path.remove(repo)
    s.path.insert(0, repo)


def _luma_chw(img_hwc: np.ndarray) -> np.ndarray:
    """HWC float[0,1] 彩色 -> (1,84,84) 灰度 CHW（与渲染 gray=True 同公式）。"""
    if img_hwc.ndim == 2:  # 已是灰度 HWC
        gray = img_hwc
    else:
        gray = (
            0.299 * img_hwc[..., 0] + 0.587 * img_hwc[..., 1] + 0.114 * img_hwc[..., 2]
        )
    return gray.astype(np.float32)[None]


class PPOPolicy(BasePolicy):
    """PPO 在线强化学习策略的 BasePolicy 适配层。"""

    algorithm = "PPO"
    obs_type = "state"

    def __init__(self, model: Any, obs_type: str = "state", frame_stack: int = 0):
        self.model = model
        self.obs_type = obs_type
        self.frame_stack = (
            int(frame_stack)
            if int(frame_stack) > 0
            else (4 if obs_type == "vision" else 0)
        )
        self.algorithm = "PPO-%s" % obs_type
        self._frames = None  # vision 路线的帧 deque

    # ---------- 观测处理 ----------
    def _model_obs(self, obs: Any) -> np.ndarray:
        """统一观测 dict（或裸 ndarray）-> SB3 模型期望的观测。"""
        if self.obs_type == "state":
            return obs["state"] if isinstance(obs, dict) else np.asarray(obs)
        img = obs["image"] if isinstance(obs, dict) else np.asarray(obs)
        frame = _luma_chw(img)  # (1,84,84)
        if self._frames is None or len(self._frames) == 0:
            # 回合首帧填满整个堆叠窗口
            self._frames = deque(
                [frame.copy() for _ in range(self.frame_stack)], maxlen=self.frame_stack
            )
        else:
            self._frames.append(frame)
        return np.concatenate(list(self._frames), axis=0)

    def reset(self) -> None:
        """回合开始清空帧堆叠（eval 每回合自动调用）。"""
        self._frames = None

    # ---------- 核心接口 ----------
    def predict(self, state: Any, deterministic: bool = True) -> np.ndarray:
        action, _ = self.model.predict(
            self._model_obs(state), deterministic=deterministic
        )
        return np.asarray(action, dtype=np.float32).reshape(-1)

    def eval(
        self,
        env: Any,
        n_episodes: int = 10,
        seed: int = 0,
        max_steps: int = 50,
        **kwargs
    ) -> EvalMetrics:
        m = eval_utils.evaluate(
            env,
            self.predict,
            self.obs_type,
            n_episodes,
            seed,
            max_steps,
            on_reset=self.reset,
        )
        return EvalMetrics(algorithm=self.algorithm, **m)

    def save(self, path: str) -> None:
        self.model.save(path)

    @classmethod
    def load(
        cls,
        path: str,
        device: Optional[str] = None,
        obs_type: Optional[str] = None,
        **kwargs
    ) -> "PPOPolicy":
        from stable_baselines3 import PPO

        if obs_type is None:
            # 从路径猜测：含 vision/rgb/cnn 的视为视觉路线
            low = str(path).lower()
            obs_type = (
                "vision" if any(k in low for k in ("vision", "rgb", "cnn")) else "state"
            )
        model = PPO.load(path, device=device or "cpu")
        return cls(model, obs_type=obs_type)

    # 两个训练脚本的 argparse 参数集不同（透传时按脚本白名单过滤）
    _STATE_ARGS = {
        "total_timesteps",
        "n_steps",
        "batch_size",
        "learning_rate",
        "ent_coef",
        "gamma",
        "gae_lambda",
        "clip_range",
        "n_epochs",
        "seed",
        "n_envs",
        "eval_freq",
        "eval_episodes",
        "save_freq",
        "out_dir",
        "name",
        "guided_reward",
    }
    _VISION_ARGS = {
        "total_timesteps",
        "n_steps",
        "batch_size",
        "learning_rate",
        "ent_coef",
        "gamma",
        "gae_lambda",
        "frame_stack",
        "rgb_preset",
        "randomize_start",
        "start_xy_range",
        "seed",
        "save_freq",
        "out_dir",
        "device",
        "clip_range",
        "max_grad_norm",
        "guided_reward",
        "ee_weight",
        "cube_weight",
        "augment",
        "crop_pad",
        "brightness_low",
        "brightness_high",
        "noise_std",
    }

    @classmethod
    def train(
        cls, config: Optional[Dict[str, Any]] = None, obs_type: str = "state", **kwargs
    ) -> Any:
        """训练入口：转发给 algos/ppo/train_{state,vision}_ppo.py，按脚本
        argparse 白名单透传（两脚本参数集不同，未知参数会被 argparse 拒绝）。"""
        import runpy
        import sys

        _repo_first(sys)  # 兄弟仓库 utils 会遮蔽本仓库 utils，必须先归位
        cfg = config or {}
        merged = dict(cfg)
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        script = "train_vision_ppo" if obs_type == "vision" else "train_state_ppo"
        allowed = cls._VISION_ARGS if obs_type == "vision" else cls._STATE_ARGS
        argv = [script + ".py"]
        for key, val in merged.items():
            if key not in allowed:
                continue
            if isinstance(val, bool):
                if val:
                    argv += ["--%s" % key.replace("_", "-")]
                continue
            if isinstance(val, (list, tuple)):
                argv += ["--%s" % key.replace("_", "-")] + [str(v) for v in val]
                continue
            argv += ["--%s" % key.replace("_", "-"), str(val)]
        old = sys.argv
        sys.argv = argv
        try:
            runpy.run_module("algos.ppo.%s" % script, run_name="__main__")
        finally:
            sys.argv = old
        return merged.get("out_dir")
