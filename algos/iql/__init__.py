# -*- coding: utf-8 -*-
"""离线强化学习 IQL（Implicit Q-Learning）算法包。

  * iql.py          Twin Q / V / 高斯策略三网 + 三个损失函数 + IQLAgent
  * replay_buffer.py 离线 batch 采样器（无需与环境交互）
  * train_iql.py    离线训练主循环（V->Q->π 依次更新、损失曲线、检查点）
  * eval_iql.py     环境评估（10 回合成功率/奖励）+ 检查点加载
  * infer_iql.py    单条轨迹可视化推理脚本

视觉主干复用 common.vision_encoder.NatureCNN，与在线 PPO 特征维度一致。
"""

from .iql import GaussianPolicy, IQLAgent, TwinQNetwork, ValueNetwork

__all__ = ["IQLAgent", "TwinQNetwork", "ValueNetwork", "GaussianPolicy"]
