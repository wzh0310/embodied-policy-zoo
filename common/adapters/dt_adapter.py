# -*- coding: utf-8 -*-
"""Decision Transformer 适配器：处理滚动上下文与 target_return。

DT 的 predict 依赖历史 (state, action, rtg, timestep) 上下文，因此适配器维护
一个 K 步滑动窗口；每步自回归预测后把真实观测/动作写回上下文（与训练分布一致）。
eval 每回合 reset 清空上下文。
"""

from typing import Any, Dict, Optional

import numpy as np
from common import eval_utils
from common.base_policy import BasePolicy, EvalMetrics


class DTPolicy(BasePolicy):
    """Decision Transformer 策略的 BasePolicy 适配层，以目标回报为条件。"""

    algorithm = "DT"
    obs_type = "state"

    def __init__(self, model: Any, target_return: float = 8.0):
        self.model = model
        self.obs_type = model.obs_type
        self.target_return = float(target_return)
        self.algorithm = "DT-%s" % model.obs_type
        self.K = model.K
        self._reset_ctx()

    def _reset_ctx(self) -> None:
        K = self.K
        if self.obs_type == "vision":
            s0 = np.zeros((K, 84, 84, 3), dtype=np.float32)
        else:
            s0 = np.zeros((K, self.model.config.get("state_dim", 13)), dtype=np.float32)
        self._ctx = dict(
            states=s0,
            actions=np.zeros((K, self.model.action_dim), dtype=np.float32),
            rtg=np.zeros((K, 1), dtype=np.float32),
            timesteps=np.zeros(K, dtype=np.int64),
            mask=np.zeros(K, dtype=np.float32),
        )
        self._step_i = 0
        self._ep_reward = 0.0
        self._last_action = None

    def reset(self) -> None:
        self._reset_ctx()

    def predict(
        self,
        state: Any,
        deterministic: bool = True,
        next_obs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """单步推理。``state`` 为统一观测 dict（或裸 ndarray 视为 state）；
        用内部上下文生成动作后写回。"""
        from algos.dt.eval_dt import act_with_context

        if isinstance(state, dict):
            state = state["state"]
        rtg_now = self.target_return - self._ep_reward
        a_norm = act_with_context(
            self.model, self._ctx, state, rtg_now, self._step_i, self._last_action
        )
        self._last_action = np.asarray(a_norm, dtype=np.float32)
        self._step_i += 1
        return eval_utils.denorm_action(a_norm)

    def observe(self, reward: float) -> None:
        """env.step 后调用，累计回报以更新 RTG。供 eval 的 on_episode_end 使用。"""
        self._ep_reward += float(reward)

    def eval(
        self,
        env: Any,
        n_episodes: int = 10,
        seed: int = 0,
        max_steps: int = 50,
        target_return: Optional[float] = None,
        **kwargs
    ) -> EvalMetrics:
        from algos.dt.eval_dt import evaluate_dt

        tr = self.target_return if target_return is None else target_return
        m = evaluate_dt(self.model, env, n_episodes, tr, seed, max_steps)
        # 只取契约字段，其余（target_return / traces）归入 extra，避免构造报错
        keys = (
            "n_episodes",
            "success_rate",
            "success_count",
            "mean_episode_reward",
            "std_episode_reward",
            "mean_episode_steps",
        )
        core = {k: m[k] for k in keys if k in m}
        extra = {"target_return": tr}
        extra.update({k: v for k, v in m.items() if k not in keys})
        return EvalMetrics(algorithm=self.algorithm, extra=extra, **core)

    def save(self, path: str) -> None:
        self.model.save(path, step=0, extra={"target_return": self.target_return})

    @classmethod
    def load(
        cls,
        path: str,
        device: Optional[str] = None,
        target_return: Optional[float] = None,
        **kwargs
    ) -> "DTPolicy":
        from algos.dt.eval_dt import load_agent

        model, ckpt = load_agent(path, device=device)
        tr = (
            target_return
            if target_return is not None
            else ckpt.get("extra", {}).get("target_return", 8.0)
        )
        return cls(model, target_return=tr)

    @classmethod
    def train(cls, config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:
        """训练入口：转发给 algos/dt/train_dt.py，kwargs 按 snake->kebab 全透传。

        ``config`` 可为 dict 或 yaml 路径字符串。
        """
        import runpy
        import sys

        argv = ["train_dt.py"]
        if isinstance(config, str):
            argv += ["--config", config]
            config = {}
        merged = dict(config or {})
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        for key, val in merged.items():
            if key == "config":
                argv += ["--config", str(val)]
                continue
            if isinstance(val, bool):
                if val:
                    argv += ["--%s" % key.replace("_", "-")]
                continue
            argv += ["--%s" % key.replace("_", "-"), str(val)]
        old = sys.argv
        sys.argv = argv
        try:
            runpy.run_module("algos.dt.train_dt", run_name="__main__")
        finally:
            sys.argv = old
        return kwargs.get("out_dir")
