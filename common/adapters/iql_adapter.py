# -*- coding: utf-8 -*-
"""IQL 适配器：把自研 IQLAgent 包装为统一 BasePolicy。

IQL 原接口：``IQLAgent.act(obs, deterministic)`` 输出 [-1,1] 动作，
``eval_iql.evaluate_iql`` 负责环境 rollout 与反归一化。适配器复用这些能力，
对外呈现统一的 predict/eval/save/load。
"""
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from common.base_policy import BasePolicy, EvalMetrics
from common import eval_utils


class IQLPolicy(BasePolicy):
    algorithm = "IQL"
    obs_type = "state"

    def __init__(self, agent: Any):
        self.agent = agent
        self.obs_type = agent.obs_type
        self.algorithm = "IQL-%s" % agent.obs_type

    # ---------- 核心接口 ----------
    def predict(self, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        norm = self.agent.act(state, deterministic=deterministic)
        return eval_utils.denorm_action(norm)

    def eval(self, env: Any, n_episodes: int = 10, seed: int = 0,
             max_steps: int = 50, **kwargs) -> EvalMetrics:
        def act_fn(obs):
            norm = self.agent.act(obs, deterministic=True)
            return eval_utils.denorm_action(norm)
        m = eval_utils.evaluate(env, act_fn, self.obs_type, n_episodes,
                                seed, max_steps)
        return EvalMetrics(algorithm=self.algorithm, **m)

    def save(self, path: str) -> None:
        self.agent.save(path)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None, **kwargs) -> "IQLPolicy":
        from algos.iql.eval_iql import load_agent
        agent = load_agent(path, device=device)
        return cls(agent)

    def train(self, config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:
        """训练入口：调用 algos/iql/train_iql.py 的 main（配置经 kwargs 传入）。"""
        import runpy
        import sys
        cfg_path = (config or {}).get("config") or kwargs.get("config")
        argv = ["train_iql.py"]
        if cfg_path:
            argv += ["--config", str(cfg_path)]
        for key in ("max_steps", "obs_type", "qualities", "device", "out_dir"):
            if key in kwargs:
                argv += ["--%s" % key.replace("_", "-"), str(kwargs[key])]
        old = sys.argv
        sys.argv = argv
        try:
            runpy.run_module("algos.iql.train_iql", run_name="__main__")
        finally:
            sys.argv = old
        return kwargs.get("out_dir")
