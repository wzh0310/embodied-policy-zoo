# -*- coding: utf-8 -*-
"""策略注册表：按算法名创建统一 BasePolicy 实例（工厂模式）。

用法::

    from common.registry import make_policy, list_policies
    policy = make_policy("iql", "/path/to/iql.pt", obs_type="state")
    metrics = policy.eval(env, n_episodes=20, seed=0, randomize_start=True)

注册表延迟导入各适配器，避免 ACT/BC 的 lerobot 依赖影响其他算法。
"""

import importlib
from pathlib import Path
from typing import List, Optional

from common.base_policy import BasePolicy

_ADAPTERS = {
    "iql": ("common.adapters.iql_adapter", "IQLPolicy"),
    "dt": ("common.adapters.dt_adapter", "DTPolicy"),
    "ppo": ("common.adapters.ppo_adapter", "PPOPolicy"),
    "act": ("common.adapters.act_adapter", "ACTPolicy"),
    "bc": ("common.adapters.bc_adapter", "BCPolicy"),
}


def list_policies() -> List[str]:
    """列出当前已注册的策略名称。

    Returns:
        list[str]: 策略名称列表。"""
    return sorted(_ADAPTERS)


def make_policy(algo: str, ckpt: Optional[str] = None, **kwargs) -> BasePolicy:
    """工厂：按算法名返回 BasePolicy 实例。

    algo: iql / dt / ppo / act / bc（大小写不敏感，支持 "iql-vision" 等后缀提示）。
    ckpt: 权重路径；若省略则构造一个待 train 的实例（部分算法支持）。
    """
    key = algo.lower().split("-")[0].split("_")[0]
    if key not in _ADAPTERS:
        raise ValueError("未知算法 %r，可用: %s" % (algo, list_policies()))
    if ckpt is not None and not Path(ckpt).exists():
        raise FileNotFoundError("权重文件不存在: %s" % ckpt)
    module, cls_name = _ADAPTERS[key]
    cls = getattr(importlib.import_module(module), cls_name)
    if ckpt is not None:
        return cls.load(ckpt, **kwargs)
    return cls(**kwargs)
