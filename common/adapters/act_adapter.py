# -*- coding: utf-8 -*-
"""ACT / BC 适配器：包装 LeRobot 生态策略（带 pre/post processor）。

ACT/BC 依赖独立的 ``lerobot`` conda 环境，mujoco 环境无法直接 import。
因此本适配器：
* 把 lerobot 相关 import 全部延迟到 ``load()``/``predict()`` 调用时；
* 在未安装 lerobot 的环境下仍可被 registry 正常导入（只在使用时报错）；
* 复用 ``scripts/eval_act.py`` 的观测构造逻辑（CHW float[0,1] canonical dict）。

ACT 是动作分块策略：一次 forward 输出 chunk 个动作，适配器内部缓存并按步弹出，
``reset()`` 清空分块，保证回合边界不串扰。
"""
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from common.base_policy import BasePolicy, EvalMetrics
from common import eval_utils


class ACTPolicy(BasePolicy):
    algorithm = "ACT"
    obs_type = "vision"

    def __init__(self, policy: Any, pre: Any, post: Any, cfg: Any,
                 device: Optional[str] = None):
        self.policy = policy
        self.pre = pre
        self.post = post
        self.cfg = cfg
        self.device = device or "cpu"
        self._chunk: List[np.ndarray] = []
        self.algorithm = "ACT"

    # ---------- 观测构造（对齐 scripts/eval_act.py）----------
    def _canonical(self, obs: np.ndarray) -> Dict[str, Any]:
        import torch
        # obs 为 eval_utils.get_obs 输出的 HWC float32 [0,1]
        img_chw = np.transpose(obs, (2, 0, 1)).astype(np.float32)
        return {
            "observation.images.main": torch.from_numpy(img_chw).unsqueeze(0),
            "observation.state": torch.zeros((1, 13), dtype=torch.float32),
        }

    def reset(self) -> None:
        self._chunk.clear()

    def predict(self, state: np.ndarray, deterministic: bool = True) -> np.ndarray:
        import torch
        if not self._chunk:
            batch = self.pre(self._canonical(state))
            with torch.inference_mode():
                out = self.policy.forward(batch)
            actions = self.post(out)["action"]
            arr = np.asarray(actions, dtype=np.float32)
            if arr.ndim == 3:      # (B, chunk, act_dim)
                arr = arr[0]
            self._chunk = [row for row in arr]
        return self._chunk.pop(0).reshape(-1)

    def eval(self, env: Any, n_episodes: int = 10, seed: int = 0,
             max_steps: int = 50, **kwargs) -> EvalMetrics:
        m = eval_utils.evaluate(env, self.predict, self.obs_type, n_episodes,
                                seed, max_steps, on_reset=self.reset)
        return EvalMetrics(algorithm=self.algorithm, **m)

    def save(self, path: str) -> None:
        # LeRobot 用目录式 checkpoint（pretrained_model/），此处保存其路径引用
        Path(path).write_text(str(getattr(self.cfg, "_checkpoint_dir", "")),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str, device: Optional[str] = None, **kwargs) -> "ACTPolicy":
        from scripts.eval_act import load_policy_from_checkpoint
        policy, pre, post, cfg = load_policy_from_checkpoint(path)
        cfg._checkpoint_dir = str(path)
        return cls(policy, pre, post, cfg, device=device)

    def train(self, config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:
        import runpy
        import sys
        argv = ["train.py"]
        cfg = config or {}
        for key in ("config", "output_dir"):
            val = cfg.get(key, kwargs.get(key))
            if val is not None:
                argv += ["--%s" % key.replace("_", "-"), str(val)]
        old = sys.argv
        sys.argv = argv
        try:
            runpy.run_path("scripts/train.py", run_name="__main__")
        finally:
            sys.argv = old
        return kwargs.get("output_dir")
