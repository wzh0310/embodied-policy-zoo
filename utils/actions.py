# -*- coding: utf-8 -*-
"""动作空间归一化工具（纯函数，无环境或模型副作用）。

统一 ``[-1,1]`` 归一化动作与环境原生动作之间的转换口径，供离线数据集构建、
IQL/DT 评估与统一评估工具复用，避免同一公式在多处漂移。
"""

from __future__ import annotations

import numpy as np


def denormalize_action(action, low, high):
    """把 ``[-1,1]`` 归一化动作映射回环境原生动作。

    Args:
        action: 归一化动作，形状 ``(4,)`` 或可展平为等长一维数组。
        low: 环境动作下界，与动作等长。
        high: 环境动作上界，与动作等长。

    Returns:
        np.ndarray: 环境原生动作，float32，一维数组。
    """
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    lo = np.asarray(low, dtype=np.float32).reshape(-1)
    hi = np.asarray(high, dtype=np.float32).reshape(-1)
    return lo + (a + 1.0) * 0.5 * (hi - lo)


def normalize_action(action, low, high, clip=True, eps=1e-8):
    """把环境原生动作映射到 ``[-1,1]``。

    Args:
        action: 环境原生动作。
        low: 环境动作下界。
        high: 环境动作上界。
        clip: 是否先把动作裁剪到 ``[low, high]``；离线数据构建需要，评估一般不需要。
        eps: 分母保护项，避免零区间除零。

    Returns:
        np.ndarray: 归一化动作，float32，一维数组。
    """
    lo = np.asarray(low, dtype=np.float32).reshape(-1)
    hi = np.asarray(high, dtype=np.float32).reshape(-1)
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    if clip:
        a = np.clip(a, lo, hi)
    return 2.0 * (a - lo) / (hi - lo + eps) - 1.0
