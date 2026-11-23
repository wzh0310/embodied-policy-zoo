# 算法说明：PPO（Proximal Policy Optimization）

> 一句话定位：**在线 RL 参照系**——不依赖任何演示数据，样本效率比离线方法
> 低两个数量级（状态 50 万步 17% 旧协议 / 统一基准 0%，视觉 200 万步最优
> checkpoint 43.7% 复核），但上限与分布外韧性可观（泛化测试 20% 为三组最高）。

## 1. 算法原理要点

- **裁剪代理目标 + GAE**：SB3 实现，状态路线 MlpPolicy（13 维），视觉路线
  CnnPolicy（NatureCNN，84×84 灰度 + 4 帧堆叠）。
- **观测口径**：训练环境输出灰度 CHW [0,1]；统一评估 dict 给彩色 HWC，
  适配器内 ITU-R 601 luma 无损恢复 + deque 帧堆叠（`reset()` 清空防串扰）。
- `normalize_images=False`（输入已归一化，避免二次缩放）。

## 2. 关键超参数

| 超参 | 状态路线 | 视觉路线 | 说明 |
|---|---|---|---|
| total_timesteps | 500000 | 2000000 | |
| n_steps | 2048 | 2048 | |
| learning_rate | 3e-4 | 2e-4 | 视觉调低 |
| ent_coef | 0.01 | 0.01 | |
| gamma / gae_lambda | 0.99 / 0.95 | 0.99 / 0.95 | |
| frame_stack | 0 | **4** | 帧堆叠消融：8%→20% |
| seed | 0 | 0 | |

## 3. 调参建议

1. **在线 RL 样本效率低是结构性的**：不要拿它和模仿学习比收敛速度；
   它的价值在不依赖专家轨迹 + 分布外韧性。
2. **引导奖励（guided reward）要小步验证再用**：量级过大直接有害
   （value_loss 爆到 348/468 而弃用）；先跑 1 万步冒烟看 value_loss。
3. **视觉路线必开帧堆叠**；crop/亮度/噪声增强才稳定，任一变化可能改变收敛。
4. **工程避坑**：renderer 懒初始化（先构造 PPO 再 reset/learn，防 GL 上下文
   与 torch CNN 冲突）；SB3 多环境 callback 按 vec step 计数，eval_freq 记得除以 n_envs；
   父进程先 render 再开 SubprocVecEnv 会 fork 死锁。

## 4. 复现命令

```bash
# 状态路线
python algos/ppo/train_state_ppo.py --total-timesteps 500000 \
  --learning-rate 3e-4 --ent-coef 0.01 --seed 0 --device cpu
# 视觉路线
python algos/ppo/train_vision_ppo.py --total-timesteps 2000000 \
  --learning-rate 2e-4 --frame-stack 4 --seed 0 --device cuda
# 统一评估
python scripts/eval_unified.py --algo ppo \
  --ckpt ${OUTPUTS_DIR}/ppo_vision/full_2m/checkpoints/vision_ppo_1800000_steps.zip \
  --episodes 100 --randomize-start
```

## 5. 深入阅读

- [状态PPO训练与评估](状态PPO训练与评估.md) / [状态PPO收敛调优与可视化报告](状态PPO收敛调优与可视化报告.md)
- [视觉PPO全量训练与调优报告](视觉PPO全量训练与调优报告.md) / [帧堆叠消融实验报告](帧堆叠消融实验报告.md)
- [GPU加速可用性纠正与修复](GPU加速可用性纠正与修复.md)
