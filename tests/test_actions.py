# -*- coding: utf-8 -*-
"""动作归一化共享工具测试（纯函数，无环境依赖）。"""

import numpy as np

from utils.actions import denormalize_action, normalize_action

LOW = np.array([-0.02, -0.02, -0.02, 0.0], dtype=np.float32)
HIGH = np.array([0.02, 0.02, 0.02, 1.0], dtype=np.float32)


def test_normalize_denormalize_roundtrip():
    """归一化输出落在 [-1,1]，反归一化后与物理动作一致。"""
    physical = np.array([0.01, -0.01, 0.0, 0.3], dtype=np.float32)
    unit = normalize_action(physical, LOW, HIGH, clip=True)
    assert unit.shape == (4,)
    assert np.all(unit >= -1.0001) and np.all(unit <= 1.0001)
    restored = denormalize_action(unit, LOW, HIGH)
    assert np.allclose(restored, physical, atol=1e-6)


def test_clip_out_of_range_action():
    """超出动作空间的输入被裁剪，不会产出越界归一化值。"""
    physical = np.array([9.0, -9.0, 0.0, 2.0], dtype=np.float32)
    unit = normalize_action(physical, LOW, HIGH, clip=True)
    assert np.all(unit >= -1.0001) and np.all(unit <= 1.0001)
