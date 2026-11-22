# -*- coding: utf-8 -*-
"""在线 PPO 适配器：包装 SB3 PPO（状态 MlpPolicy / 视觉 CnnPolicy）。

SB3 的 predict 直接接收环境 obs 并输出环境原生动作，无需反归一化。
视觉路线训练时用了 4 帧堆叠，评估需配合 VecFrameStack；适配器支持传入
已堆叠的 VecEnv，或单帧 obs（此时不做堆叠，供快速验证）。
"""
from typing import Any, Dict, Optional

import numpy as np

from common.base_policy import BasePolicy, EvalMetrics
from common import eval_utils


class PPOPolicy(BasePolicy):
    algorithm = "PPO"
    obs_type = "state"

    def __init__(self, model: Any, obs_type: str = "state",
                 frame_stack: int = 0):
        self.model = model
        self.obs_type = obs_type
        self.frame_stack = int(frame_stack)
        self.algorithm = "PPO-%s" % obs_type

    def predict(self, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        # SB3 predict 对单帧 obs 会自动加 batch 维
        action, _ = self.model.predict(state, deterministic=deterministic)
        return np.asarray(action, dtype=np.float32).reshape(-1)

    def eval(self, env: Any, n_episodes: int = 10, seed: int = 0,
             max_steps: int = 50, **kwargs) -> EvalMetrics:
        def act_fn(obs):
            a, _ = self.model.predict(obs, deterministic=True)
            return np.asarray(a, dtype=np.float32).reshape(-1)
        m = eval_utils.evaluate(env, act_fn, self.obs_type, n_episodes,
                                seed, max_steps)
        return EvalMetrics(algorithm=self.algorithm, **m)

    def save(self, path: str) -> None:
        self.model.save(path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None,
             obs_type: Optional[str] = None, **kwargs) -> "PPOPolicy":
        from stable_baselines3 import PPO
        if obs_type is None:
            # 从路径猜测：含 vision/rgb/cnn 的视为视觉路线
            low = str(path).lower()
            obs_type = "vision" if any(
                k in low for k in ("vision", "rgb", "cnn")) else "state"
        model = PPO.load(path, device=device or "cpu")
        return cls(model, obs_type=obs_type)

    def train(self, config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:
        import runpy
        import sys
        cfg = config or {}
        script = ("train_vision_ppo" if self.obs_type == "vision"
                  else "train_state_ppo")
        argv = [script + ".py"]
        for key in ("max_steps", "device", "out_dir"):
            val = cfg.get(key, kwargs.get(key))
            if val is not None:
                argv += ["--%s" % key.replace("_", "-"), str(val)]
        old = sys.argv
        sys.argv = argv
        try:
            runpy.run_module("algos.ppo.%s" % script, run_name="__main__")
        finally:
            sys.argv = old
        return kwargs.get("out_dir")
