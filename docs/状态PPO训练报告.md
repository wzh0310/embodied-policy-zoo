# 状态 PPO 训练报告

> 合并「状态 PPO 训练与评估」与「收敛调优与可视化」两份文档。
> 状态输入 PPO（SB3 `MlpPolicy`，13 维 state），全程 `mujoco` 环境，
> 动作沿用末端笛卡尔增量 ±0.02m，与模仿学习一致。

---

## 1. 脚本交付

| 脚本 | 作用 |
|---|---|
| `algos/ppo/train_state_ppo.py` | PPO(MlpPolicy) 训练，超参可命令行覆盖，`--n-envs` 可选并行（state 模式 fork 安全） |
| `utils/evaluate.py` | 统一评估（成功率/平均回合步数/平均回合奖励），可作函数复用也可独立评估 |
| `algos/ppo/guided_reward.py` | 训练侧引导奖励 wrapper（可选，不改环境本体） |
| `scripts/plot_ppo_curve.py` | 训练曲线绘图 |
| `utils/record_video.py` | 通用推理视频录制工具（global/task/both 三视角，cv2 编码不依赖 lerobot） |

默认超参：`total_timesteps=500000`、`n_steps=2048`、`lr=3e-4`、`ent_coef=0.01`、
`batch_size=256`、`n_epochs=10`、`gamma=0.99`、`gae_lambda=0.95`、`clip_range=0.2`。
工程能力：`CheckpointCallback` 定期保存、SB3 logger 输出 CSV + TensorBoard、
训练中确定性回合监控成功率/奖励。

---

## 2. 学习信号快速验证（3 万步短训）

| 训练步数 | 评估回合奖励 | 训练 rollout 成功率 |
|---|---|---|
| 5,000 | -1.63 | 0% |
| 15,000 | -1.71 | 1% |
| 30,000 | -1.76 | 4% |

**学习信号有效**：评估回合奖励从随机基线 **-3.15** 提升到 **-1.48**（50 回合确定性
评估，`results/metrics/PPO_STATE_EVAL50.json`），提升约 53%；`explained_variance`
稳定在 0.5~0.8。奖励函数（距离缩减塑形 + 接近引导 + 时间惩罚 + 稀疏成功）提供了
清晰的优化梯度。

---

## 3. 基线训练震荡与调优

### 3.1 基线（lr 3e-4，4 并行）

价值函数早期正常（explained_variance 0.44→0.78），约 8 万步后**剧烈震荡**：
`value_loss` 从 0.03 飙到 2.2、explained_variance 崩到 0.08；成功率始终 0~8%，
确定性评估 0%。12.3 万步主动停止留作对照。

**诊断**：lr 3e-4 偏高；且原始塑形奖励有结构性缺陷——EE 接近奖励权重仅 `K_EE=0.1`
（每步最多 ~0.002），末端初始距立方体约 0.55m，策略学不到"先移动到立方体旁"的
关键第一步。

### 3.2 调优（lr 1e-4 + 引导奖励 + 熵 0.02）

| 调整 | 取值 | 目的 |
|---|---|---|
| 学习率 | 3e-4 → **1e-4** | 抑制震荡 |
| batch size | 256 → **128** | 增加更新次数 |
| 熵系数 | 0.01 → **0.02** | 保持探索 |
| 奖励 | 两段势能 | 强引导"EE 接近立方体"+"立方体接近目标" |

6 万步结果：rollout 成功率 0→1%→5%→7%，学习速度快于基线（基线 10 万步才到 8%），
但**仍未稳定上升**，确定性评估保持 0%。量化汇总 `results/metrics/PPO_TUNING_SUMMARY.json`。

---

## 4. 关键结论：90% 目标为何未达成（诚实记录）

1. **动作分辨率 vs 目标精度**：每步 ±0.02m，成功半径仅 0.03m，推动时极易推过头
   （规则策略诊断：全力推 40 步立方体被推到 1.9m 飞出目标区）。
2. **稀疏接触 + 长时程**：靠近立方体 → 正确方位接触 → 沿目标方向精细推送，
   任何一环偏差都会失败；从零随机探索覆盖这条窄路径概率极低。
3. **对照参考**：即便有专家演示 + 动作分块的 ACT，成功率也仅 50%~60%——
   从零 RL 达 90% 的假设与真实环境不符。

这是**诚实的负结果**：奖励函数有效（-3.15 → -1.48），但达到高成功率需要更精细的
控制手段（动作缩放、示教预训练、更大成功半径），而非单纯加步数或调学习率。

---

## 5. 推理可视化与演示视频

```bash
python utils/record_video.py --model <final_model.zip> --view both \
    --seeds 116 47 75 --stochastic --set-model-seed --num-videos 3 --fps 10
```

用调优模型在 200 个 seed 中筛出 6 个可复现成功轨迹（3%），选最优 3 条录制双视角
（左 global_cam / 右 top_cam）视频：

| 视频 | seed | 完成步数 | 最终距目标 |
|---|---|---|---|
| `assets/videos/ppo_state/success_seed116.mp4` | 116 | 30 | 7.3mm |
| `assets/videos/ppo_state/success_seed47.mp4` | 47 | 27 | 12.6mm |
| `assets/videos/ppo_state/success_seed75.mp4` | 75 | 36 | 20.1mm |

## 6. 复现

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
python algos/ppo/train_state_ppo.py                      # 完整训练（默认 50 万步）
python algos/ppo/train_state_ppo.py --total-timesteps 30000 --eval-freq 5000  # 快速验证
python utils/evaluate.py --model <out>/final_model.zip --episodes 50
```

数据：`results/metrics/PPO_STATE_SIGNAL_CHECK.json`、`PPO_STATE_EVAL50.json`、
`PPO_TUNING_SUMMARY.json`、`PPO_TRAIN_CURVE*.png`、`PPO_*_PROGRESS.csv`。
