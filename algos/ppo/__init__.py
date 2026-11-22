# -*- coding: utf-8 -*-
"""在线强化学习（PPO）算法模块。

本包实现 PushCube 任务的两条在线 RL 路线，与兄弟包的 ACT/BC 模仿学习共享同一套
环境、动作空间（末端笛卡尔增量 ±0.02m）与评估口径，保证横向可比：

  * train_state_ppo.py     状态输入 PPO（SB3 MlpPolicy，13 维低维状态，headless CPU 可跑）
  * train_rgb_ppo.py       视觉 PPO 早期验证版（CnnPolicy，84×84 灰度单帧）
  * train_vision_ppo.py    端到端视觉 PPO（CnnPolicy + NatureCNN + 4 帧堆叠，默认 200 万步）
  * vision_augmentation.py 训练侧图像增强 wrapper（平移裁剪 + 亮度/噪声抖动）
  * guided_reward.py       训练侧引导式奖励 wrapper（两段式势能，稀疏奖励的兜底）

设计约定：所有 wrapper 只作用于训练侧，不改变环境本体与评估/推理行为；视觉预处理
由环境输出 CHW float32 [0,1]，故 SB3 侧统一 normalize_images=False。

完整使用说明见 docs/RL_USAGE_GUIDE.md，实验结果见 docs/COMPARISON_REPORT.md。
"""
