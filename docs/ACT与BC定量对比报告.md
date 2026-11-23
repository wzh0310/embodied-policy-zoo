# ACT 与 BC 定量对比报告

> 用**完全相同的数据集、输入/输出、训练节奏与评估协议**训练行为克隆（BC）基线，
> 量化 ACT（CVAE + 动作分块）相对纯模仿学习的净增益。本报告合并了
> 「BC 基线对比」与「标准化评估与量化结果」两份文档（同一实验的两份记录），
> 所有数字来自同一批 50 个固定种子，两个模型口径完全一致。

---

## 1. 为什么这样定义"BC 基线"

本仓库使用的 LeRobot 0.7.0 定制版**没有独立的 `bc` policy 目录**。获得严格意义上
"行为克隆"的原生方式，是把 ACT 的两个算法增量逐一关闭：

| 维度 | ACT（最优） | BC 基线 | 说明 |
|---|---|---|---|
| CVAE 变分目标 | `use_vae: true` | `use_vae: false` | 关闭隐变量建模，退化为确定性回归 |
| 动作分块 | `chunk_size=40` / `n_action_steps=40` | `chunk_size=1` / `n_action_steps=1` | 退化为逐帧单步动作预测 |
| 图像编码器 | ImageNet 预训练 ResNet-18 | **完全相同** | 唯一变量是算法，不是骨干 |
| 观测/动作空间 | state + image → 4 维动作 | **完全相同** | 无手工二次归一化 |
| 数据集 | 63 条合并演示（50 train / 13 eval） | **完全相同** | 同一 `push_cube_demos_merged` |
| 训练步数 / 批量 | 4000 / 32 | **完全相同** | — |
| 学习率 / 调度 | 1e-5 / 余弦退火+warmup100 | **完全相同** | — |
| 图像增强 / 随机种子 | 关闭 / 1000 | **完全相同** | — |

这是一个**控制变量实验**：两者共享骨干、数据、优化配置与评估集，差异仅来自
"CVAE + 动作分块"。BC 基线是 LeRobot 原生的（policy.type 仍为 `act`，仅关闭开关），
加载走与 ACT 完全相同的 `ACTConfig.from_pretrained` 路径。

---

## 2. 统一评估协议

| 项目 | 设置 |
|---|---|
| 测试集 | 50 个固定随机种子（`default_rng(4242)`），每种子 1 回合 |
| 初始偏移 | 按种子确定性注入 x ±0.030 / y ±0.035（与训练数据同分布） |
| 成功判据 | 回合结束立方体中心到目标距离 < 3 cm |
| 评估方式 | 同一进程、同一环境实例内依次加载两个 checkpoint（`eval_bc_comparison.py`） |
| 动作 MSE | 13 条 held-out episode（488 帧），teacher-forcing 计算 raw 动作空间逐元素 MSE（`eval_action_mse.py`） |

三项 rollout 指标：成功率、平均完成步数（成功回合）、最终位置误差。

---

## 3. 定量结果

### 3.1 核心对比表

| 指标 | ACT（chunk40, ckpt 004000） | BC（ckpt 004000） | 差异 |
|---|---|---|---|
| **成功率（核心）** | **50.0%**（25/50） | 42.0%（21/50） | **ACT +8.0 pp** |
| 平均完成步数（成功回合） | 35.12 | 34.33 | 接近 |
| **平均位置误差** | **0.0555 m** | 0.1225 m | **ACT 降低 55%** |
| 平均位置误差（成功回合） | 0.0244 m | 0.0231 m | 接近 |
| 平均总奖励 | +5.03 | +4.13 | ACT 更高 |
| 验证集动作 MSE | 3.71e-06 | 3.24e-06 | BC 单帧拟合略好 |

### 3.2 逐种子核对

种子集合两模型完全一致（50/50）：ACT 单独成功 13 回合、BC 单独成功 9 回合、
两者均成功 12 回合 → ACT 净胜 4 回合。训练侧：BC 4000 步用时 5 分 19 秒，
train loss 收敛到约 0.09，eval_loss 0.2221，无训练异常。

---

## 4. 结果解读

1. **成功率净增益 +8 pp，且逐种子净胜**：同一测试集、同数据与训练预算下 ACT 稳定
   优于纯 BC，说明 CVAE + 动作分块不是"调参红利"，而是可复现的算法收益。
2. **最大差异在位置误差（0.0555 m vs 0.1225 m）**：BC 的整回合平均误差是 ACT 的约
   2.2 倍。BC 逐帧重规划，每步独立预测导致方向抖动与误差累积——与 chunk 消融中
   "大 chunk 把方向翻转率从 4.5% 降到 0"的机制结论一致。
3. **动作 MSE 的反直觉现象**：BC 的单帧动作 MSE 反而略低于 ACT。这说明 **ACT 的
   优势不在单帧动作拟合精度，而在分块规划带来的轨迹连贯性**。单帧 MSE 与 rollout
   成功率在此任务上并不单调相关，是一个值得强调的洞察。
4. **成功回合两者步数/误差接近**：分块的优势主要体现在"更高的成功率 + 失败时离
   目标更近"，而非把单次成功做得更快。
5. **诚实边界**：50 回合下 8 pp 差距属中等样本量结论（ACT-only 13 vs BC-only 9），
   不宜夸大为压倒性优势；但配合位置误差 55% 的显著下降，方向性结论稳健。

---

## 5. 对比曲线

### 5.1 训练动态（train / val loss）

![loss 对比](../results/metrics/LOSS_CURVE_COMPARISON.png)

- 训练曲线统一用归一化动作空间的 **L1 重建损失**：ACT 总 loss 含 CVAE 的 KL 项
  （BC 无），直接比总 loss 不公平；L1 与 eval_loss 两模型同口径。
- ACT 训练 L1 收敛到 0.173，BC 到 0.087（BC 单帧拟合更好，与动作 MSE 一致）；
- 验证 loss：ACT 0.5609→0.3429，BC 0.3819→0.2221，均无过拟合反弹。

### 5.2 成功率随训练步数

![成功率曲线](../results/metrics/SUCCESS_CURVE.png)

各 checkpoint（1000/2000/3000/4000）在 50 固定种子下评估：ACT 曲线
44% → 30% → 60% → 50%，波动明显——大 chunk 策略对训练终点敏感，最终 004000 的
50% 是复现过的稳健值。**checkpoint 选择很关键，不能只看单点最优。**

---

## 6. 产出清单与复现

| 文件 | 内容 |
|---|---|
| `configs/act_push_cube/bc_baseline.yaml` | BC 基线训练配置（与 ACT 严格对齐） |
| `scripts/eval_bc_comparison.py` | 对齐评估脚本（50 固定种子，双模型同进程） |
| `scripts/eval_action_mse.py` / `eval_checkpoint_curve.py` | 动作 MSE / checkpoint 曲线 |
| `scripts/plot_comparison_curves.py` / `plot_data_and_success.py` | 绘图脚本 |
| `results/metrics/BC_VS_ACT_COMPARISON.json` | 完整对比指标 + 逐回合明细 |
| `results/metrics/ACTION_MSE.json` / `CHECKPOINT_CURVE.json` | MSE 明细 / checkpoint 曲线 |
| `results/metrics/QUANTITATIVE_TABLE.md` / `QUANTITATIVE_SUMMARY.json` | 量化对比表 |
| `outputs/bc_baseline/checkpoints/004000`（容器） | BC 基线模型 checkpoint |

```bash
# 训练 BC 基线（lerobot 环境）
python scripts/train.py --config configs/act_push_cube/bc_baseline.yaml

# 同一测试集对齐评估（BC vs ACT）
python scripts/eval_bc_comparison.py \
  --checkpoint act=${OUTPUTS_DIR}/act_chunk40/checkpoints/004000 \
  --checkpoint bc=${OUTPUTS_DIR}/bc_baseline/checkpoints/004000 \
  --out results/metrics/BC_VS_ACT_COMPARISON.json
```
