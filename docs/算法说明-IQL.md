# 算法说明：IQL（Implicit Q-Learning）

> 一句话定位：**离线 RL 的稳健首选**——无需在线交互、不查询分布外动作，
> 本任务上 55%（±3cm、100 回合），与调优后 DT 并列第一。

## 1. 算法原理要点

- **Expectile 回归拟合 V**：V 网络用分位数回归拟合 Q 的左分位
  （τ=0.8 时 V 逼近 Q 高分位），从而**只从数据内动作估计最优价值**，
  从根本上规避分布外动作过估计（无需策略查询 maxQ）。
- **AWR 策略提取**：优势权重 `exp(clamp(βA, max=expectile_clip))` 加权的
  行为克隆，把高优势样本的权重拉高；指数上限防 float32 溢出。
- **数值稳定三件套**（缺一必然 NaN，见调参报告第 2 节）：优势标准化、
  expectile_clip=20、编码器学习率 1/10。

## 2. 关键超参数（`configs/policies/iql.yaml`，调参结论）

| 超参 | 取值 | 说明 |
|---|---|---|
| tau | 0.8 | **τ=0.7 已证伪**（V 退化为均值，成功率 0%）；τ 消融见对比报告第 6 节 |
| beta | 1.0 | β=3.0 把权重集中到极少数样本，反降 |
| learning_rate | 1e-4 | 优于 3e-4 |
| encoder_lr_ratio | 0.1 | 编码器 LR × 0.1，防图像特征震荡 |
| adv_normalize | true | 优势标准化 |
| expectile_clip | 20 | 须 < ~80 |
| data.qualities | **expert** | expert-only 55% vs 全量混合 10%，**数据质量 > 超参** |
| max_steps | 10000 | 更长训练（3 万步）波动下降，未继续上升 |
| gamma | 0.99 | |

## 3. 调参建议

1. **离线 RL 不要套在线 RL 思路**：学习率更小、**不需要熵正则**、
   不需要 reward shaping；把精力花在数据质量筛选上。
2. **τ 下界 0.8 起调**：τ≤0.7 明确有害（V 贴均值、优势信号弱），
   0.8–0.9 区间适合 expert-only 数据（τ 消融）；混合数据下需重标定。
3. **先做数据配比消融再做超参**：random 数据（0% 成功）混入会摊薄专家优势。
4. 训练期评估必须随机起点 + 足够回合数（≥30），固定起点会严重误导。

## 4. 复现命令

```bash
python algos/iql/train_iql.py --obs-type state --qualities expert \
  --max-steps 10000 --batch-size 256 --learning-rate 1e-4 \
  --tau 0.8 --beta 1.0 --encoder-lr-ratio 0.1 --adv-normalize \
  --eval-every 2000 --eval-episodes 30 --eval-randomize-start \
  --seed 0 --device cuda --out-dir ${OUTPUTS_DIR}/iql/expert_only
python scripts/eval_unified.py --algo iql \
  --ckpt ${OUTPUTS_DIR}/iql/expert_only/checkpoints/iql_10000.pt \
  --episodes 100 --randomize-start
```

## 5. 深入阅读

- [IQL核心理论与视觉适配架构](IQL核心理论与视觉适配架构.md) /
  [IQL调参与收敛验证报告](IQL调参与收敛验证报告.md)
- τ 消融：《对比实验数据整理与分析报告》第 6 节（`results/metrics/IQL_TAU_ABLATION.json`）
