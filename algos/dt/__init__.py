# -*- coding: utf-8 -*-
"""Decision Transformer 序列建模离线 RL 模块。

  * DT_THEORY.md（docs/）      序列建模理论、与 ACT 异同、四个关键技术点
  * sequence_dataset.py        按回合切分、RTG 自动计算的 DT 序列数据加载器

数据来自 data/offline_pushcube.hdf5（expert/medium/random 混合质量），
与 IQL/PPO/ACT 共享同一环境与评估口径。
"""
from .sequence_dataset import DTSequenceDataset, compute_rtg

__all__ = ["DTSequenceDataset", "compute_rtg"]
