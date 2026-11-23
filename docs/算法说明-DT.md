# 算法说明：Decision Transformer（DT）

> 一句话定位：**把策略学习变成序列建模**——以目标回报为条件的自回归 Transformer，
> 调优后 55% 追平 IQL，泛化性三算法中最平坦（56→48→48%）。

## 1. 算法原理要点

- **return-to-go 条件化**：把 (return-to-go, state, action) 三元组序列喂给
  因果 Transformer，推理时给定目标回报即条件生成动作——"我要拿到 8 分，
  该做什么动作"。
- **时序上下文**：最近 K=20 个时间步作为上下文窗口（相对全序列回放，
  训练序列采样便宜且稳定）。
- **action_norm**：动作 z-score 归一化（调优新增），推理端透明反归一化，
  保证回归稳定。

## 2. 关键超参数（`configs/policies/dt.yaml`，mix20_norm 调优配置）

| 超参 | 取值 | 说明 |
|---|---|---|
| K | 20 | 上下文长度 |
| d_model / n_layers / n_heads | 128 / 3 / 4 | 小任务下小模型足够 |
| learning_rate | 3e-4 | 更接近大模型调参思路 |
| weight_decay | 1e-4 | 序列模型重视权重衰减 |
| grad_clip | 1.0 | |
| action_norm | true | 动作 z-score 归一化（调优关键项之一） |
| data.qualities | [expert, medium, random] 混合 | mix20 配比缓解过拟合 |
| **target_return** | **8.0** | **必须标定**：扫 4–11 得 52%@8；过高/过低都损害性能 |
| max_steps | 20000 | batch 128 |
| eval.target_return 标定 | sweep_target.py | 每换数据规模必须重扫 |

## 3. 调参建议

1. **target_return 标定是 DT 的第一件事**：DT 的性能对目标回报极敏感，
   `algos/dt/sweep_target.py` 一条命令扫完；换数据规模（10/30/100 条）必须重标——
   样本效率实验中 30 条档 50% 好于 100 条档 20%，就是标定失配的教训。
2. **DT 更接近大模型调参**：重视学习率 + 权重衰减 + 梯度裁剪，
   不适用 PPO 式的熵/裁剪范围调参。
3. **小数据易过拟合**：混合数据配比（mix20）优于纯 expert；训练期评估曲线波动大，
   以 best_model.pt（按训练内评估保存）为准。
4. **预训练视觉编码器：冻结有用、微调有害**（视觉路线实测：冻结期 10%→30%，
   解冻微调回落到 20%→10%）。

## 4. 复现命令

```bash
python algos/dt/train_dt.py --obs-type state \
  --qualities expert medium random --target-return 8 \
  --max-steps 20000 --batch-size 128 --learning-rate 3e-4 \
  --weight-decay 1e-4 --grad-clip 1.0 --action-norm \
  --seed 0 --device cuda --out-dir ${OUTPUTS_DIR}/dt/tune_state/mix20_norm
python scripts/eval_unified.py --algo dt \
  --ckpt ${OUTPUTS_DIR}/dt/tune_state/mix20_norm/best_model.pt \
  --target-return 8 --episodes 100 --randomize-start
```

## 5. 深入阅读

- [决策Transformer核心理论](决策Transformer核心理论.md) /
  [决策Transformer实现报告](决策Transformer实现报告.md) /
  [DT调优与离线算法横向对比报告](DT调优与离线算法横向对比报告.md)
