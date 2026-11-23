# -*- coding: utf-8 -*-
"""Decision Transformer 序列建模离线 RL 模块。

  * docs/决策Transformer核心理论.md            序列建模理论、与 ACT 异同、四个关键技术点
  * sequence_dataset.py          按回合切分、RTG 自动计算的 DT 序列数据加载器
  * decision_transformer.py      四嵌入 + ACT 风格因果 Transformer + 动作头
  * train_dt.py / eval_dt.py     离线训练主循环 / 目标回报条件自回归评估

数据来自 data/offline_pushcube.hdf5（expert/medium/random 混合质量），
与 IQL/PPO/ACT 共享同一环境与评估口径。
"""
from .sequence_dataset import DTSequenceDataset, compute_rtg
from .decision_transformer import DecisionTransformer

__all__ = ["DTSequenceDataset", "compute_rtg", "DecisionTransformer"]
