# -*- coding: utf-8 -*-
"""跨仓环境加载测试：通过 envs.paths 解析兄弟仓库环境并做一次步进。"""

import numpy as np

from pushcube_envs.push_cube_env import PushCubeEnv


def test_shared_env_reset_step():
    """状态观测 13 维，动作 4 维，返回 Gymnasium 五元组。"""
    env = PushCubeEnv(obs_mode="state", render_mode=None)
    try:
        obs, _ = env.reset(seed=3)
        assert np.asarray(obs).shape == (13,)
        assert env.action_space.shape == (4,)
        result = env.step(np.zeros(4, dtype=np.float32))
        assert len(result) == 5
        assert np.asarray(result[0]).shape == (13,)
    finally:
        env.close()
