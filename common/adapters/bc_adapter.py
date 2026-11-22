# -*- coding: utf-8 -*-
"""BC 适配器：LeRobot 生态的行为克隆基线（等价于 chunk=1 的 ACT）。

BC 与 ACT 共用 make_policy / pre-post processor 流程，仅配置不同，
因此直接复用 ACTPolicy 的推理与评估逻辑，只覆盖算法标识。
"""
from typing import Any, Optional

from .act_adapter import ACTPolicy


class BCPolicy(ACTPolicy):
    algorithm = "BC"

    @classmethod
    def load(cls, path: str, device: Optional[str] = None, **kwargs) -> "BCPolicy":
        from scripts.eval_act import load_policy_from_checkpoint
        policy, pre, post, cfg = load_policy_from_checkpoint(path)
        # 强制 chunk=1：BC 每次只预测一步动作
        try:
            cfg.chunk_size = 1
            if hasattr(policy, "config"):
                policy.config.chunk_size = 1
        except (AttributeError, TypeError):
            pass
        cfg._checkpoint_dir = str(path)
        return cls(policy, pre, post, cfg, device=device)
