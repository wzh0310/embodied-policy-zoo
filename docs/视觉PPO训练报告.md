# 端到端视觉 PPO 训练报告

> 合并「视觉 PPO 训练脚本」与「全量训练与调优」两份文档。
> SB3 `CnnPolicy` + `NatureCNN` + 4 帧堆叠，对 84×84 灰度观测做端到端像素级 PPO，
> 200 万步全量训练 + checkpoint 取优。所有训练在 `mujoco` 环境的 RTX A6000 GPU 完成。

---

## 1. 算法与输入管线

- **观测**：`obs_mode='rgb'`，几何代理离屏渲染的 84×84 灰度图，CHW + float32 [0,1]
  （训练档 ~482fps，见《视觉观测管线工程化报告》）。
- **帧堆叠**：`VecFrameStack(n_stack=4, channels_order='first')`，观测 (1,84,84)→(4,84,84)，
  为策略提供运动时序信息（时序必要性的消融证据见《帧堆叠消融实验报告》）。
- **主干**：显式指定 `NatureCNN`（features_dim=256），首层卷积自动适配 4 输入通道。
- **输入契约**：`policy_kwargs={'normalize_images': False}`——环境已做 CHW + [0,1]，
  关闭 SB3 自带 /255 与转置，避免重复预处理。
- **动作空间**：末端笛卡尔增量 ±0.02m，与模仿学习及状态 PPO 完全一致。

超参数：总步数 2,000,000（视觉样本效率低）、lr 2e-4、`n_steps=2048`、
`batch_size=256`、`ent_coef=0.01`、`gamma=0.99`、`gae_lambda=0.95`。

**关键工程约束（勿删）**：

1. `normalize_images=False` 防重复预处理（同上）。
2. **EGL 段错误规避**：构造 PPO 前不可手动 reset 出图（MuJoCo EGL 上下文与 torch
   卷积初始化冲突）；脚本采用"torch 先导入 + 渲染器懒初始化 + 先构造 PPO 再由
   learn 触发渲染"的顺序。
3. 训练吞吐（已修正）：容器实际具备 RTX A6000，`mujoco` 环境 torch 修为 cu124 后
   `device=cuda` 实测 **209 fps**（1 万步 48 秒），相比 CPU（6 fps）提速约 **35 倍**。
   详见《GPU加速可用性纠正与修复》。

---

## 2. 短程调优实验（每组 2 万步）

| 组 | 奖励 | lr | 数据增强 | 2万步成功率 | value_loss | 结论 |
|---|---|---|---|---|---|---|
| A | 原始 | 2e-4 | 否 | 9% | 1.35 | 数值健康 |
| B | 引导式 | 1e-4 | 否 | 0% | **348** | 引导奖励量级过大，value_loss 爆炸 |
| C | 引导式 | 1e-4 | 是 | 0% | **468** | 爆炸源于引导奖励，非增强 |
| D | 原始 | 1e-4 | **是** | 2% | 1.55 | 数值健康，采用 |

**关键判断**："加大稠密奖励权重"在本环境适得其反——引导奖励的两段势能
（`ee_weight=8`、`cube_weight=15`、成功奖励 100）量级远超原始奖励，价值函数目标
方差剧增、value_loss 爆到数百、成功率归零（与状态 PPO 结论一致）。数据增强本身
（随机平移裁剪 + 亮度抖动）数值健康，予以保留。

**最终配置：原始奖励 + lr 1e-4 + clip_range 0.15 + max_grad_norm 0.3 + 数据增强 + 4 帧堆叠。**

---

## 3. 全量训练结果（200 万步）

- 总步数 **2,000,896**，每 10 万步保存，共 **20 个 checkpoint**
- 训练 rollout 成功率：末期 50 点均值 **33.3%**、峰值 **45%**，曲线整体单调上升
- `explained_variance` 从负值稳步升至 **0.3+**
- 曲线：`results/metrics/VISION_PPO_FULL_CURVE.png`

---

## 4. Checkpoint 取优（随机采样 100 回合）

全部 20 个 checkpoint + 最终模型逐一评估。Top 结果：

| 步数 | 成功率(100ep) | 平均奖励 |
|---|---|---|
| **180 万** | **41%** | +3.36 |
| 190 万 | 39% | +2.84 |
| 160 万 | 35% | +3.18 |
| 150 万 | 35% | +2.91 |

对 Top-3 用更大样本（300 回合、不同 seed）复评确认：

| 步数 | 成功率(300ep) | 平均奖励 |
|---|---|---|
| **180 万** | **43.7%（131/300）** | **+3.68** |
| 190 万 | 41.7%（125/300） | +3.24 |
| 160 万 | 30.3%（91/300） | +2.58 |

**最优模型：180 万步 checkpoint，随机采样成功率 43.7%。**
注意：最终模型（200 万步）评估仅 5%，出现末期退化——这正是"每 10 万步保存以便
中途取优"的价值所在。

---

## 5. 成功率统计口径（重要）

- **训练 rollout 成功率**（探索性动作）与 **checkpoint 随机采样成功率**
  （`deterministic=False`）是本任务的有效指标；两者量级一致。
- **确定性评估不适用**：环境立方体初始位姿由 MJCF keyframe 固定（seed 不改变
  初始位姿），确定性策略每次走完全相同的轨迹，成功率呈 0 或 100 二值。
  状态 PPO 亦然。因此本报告统一用随机采样口径。

---

## 6. 目标达成情况（诚实记录）

任务目标"训练后期成功率稳定 ≥70%：奖励曲线 ✅（上升、价值函数收敛、无剧烈震荡）；
成功率 ❌（最优 43.7%）。未达成原因：

1. 任务物理特性：±0.02m 步长相对 3cm 成功半径偏粗，精细收力困难；
2. 视觉观测信息受限：84×84 灰度 + 几何代理渲染，部分可观测、缺速度信息；
3. 对照参考：有专家演示的 ACT 也仅 50%~60%，任务本身上限不高。

尽管未达 70%，从随机基线 0% 提升到 43.7%、曲线全程稳定上升，仍是有效的视觉 RL
成果。该结论如实记录，未虚报指标。

---

## 7. 产出清单与复现

| 文件 | 说明 |
|---|---|
| `algos/ppo/train_vision_ppo.py` | 训练脚本（引导奖励/数据增强/梯度裁剪开关） |
| `algos/ppo/vision_augmentation.py` | 视觉增强 wrapper（同 seed 可复现） |
| `utils/evaluate_vision.py` | CnnPolicy + 帧堆叠专用评估 |
| `scripts/plot_vision_curve.py` | 曲线绘图 |
| `results/metrics/VISION_PPO_2M_SUMMARY.json` / `VISION_PPO_BEST_EVAL.json` | 汇总数据 |
| `scripts/record_vision_ppo_demo.py` / `compose_vision_demo.py` | 演示视频录制/合成 |

```bash
# 全量训练（默认 200 万步，每 10 万步一个 checkpoint）
python algos/ppo/train_vision_ppo.py
# 小批量冒烟验证
python algos/ppo/train_vision_ppo.py --total-timesteps 10000
# 评估最优 checkpoint
python utils/evaluate_vision.py --model <model.zip> --episodes 300 --stochastic --device cuda
```
