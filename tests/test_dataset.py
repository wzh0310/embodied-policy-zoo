# -*- coding: utf-8 -*-
"""离线数据集读取与批次格式测试。"""

from data.offline_dataset import load_dataset, load_meta


def test_offline_dataset_flat_shapes():
    """轨迹扁平化后的观测/动作/状态维度与训练契约一致。"""
    ds = load_dataset(qualities=["expert"])
    assert len(ds) > 0
    images, actions, rewards, dones, states = ds.flat(qualities=["expert"])
    assert images.ndim == 4 and images.shape[1:] == (84, 84, 3)
    assert actions.ndim == 2 and actions.shape[1] == 4
    assert states.ndim == 2 and states.shape[1] == 13
    assert rewards.shape[0] == actions.shape[0]
    assert dones.shape[0] == actions.shape[0]


def test_meta_action_range():
    """数据集元信息含 4 维动作上下界。"""
    meta = load_meta()
    assert len(meta["action"]["low"]) == 4
    assert len(meta["action"]["high"]) == 4
