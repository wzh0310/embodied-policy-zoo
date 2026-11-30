# -*- coding: utf-8 -*-
"""BC 适配器：LeRobot 生态的行为克隆基线（等价于 chunk=1 的 ACT）。

BC 与 ACT 共用 make_policy / pre-post processor 流程，仅配置不同，
因此直接复用 ACTPolicy 的推理与评估逻辑，只覆盖算法标识。
"""

from typing import Any, Optional

from .act_adapter import ACTPolicy


class BCPolicy(ACTPolicy):
    """行为克隆（BC）策略的 BasePolicy 适配层。"""

    algorithm = "BC"

    @classmethod
    def load(cls, path: str, device: Optional[str] = None, **kwargs) -> "BCPolicy":
        pol = super().load(path, device=device, **kwargs)
        # 强制 chunk=1：BC 每次只预测一步动作
        try:
            pol.cfg.chunk_size = 1
            if hasattr(pol.policy, "config"):
                pol.policy.config.chunk_size = 1
        except (AttributeError, TypeError):
            pass
        return pol
