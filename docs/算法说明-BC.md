# 算法说明：BC（行为克隆基线）

> 一句话定位：**ACT 的净增益度量基准**——逐帧单步动作回归，与 ACT 完全同框，
> 用于把"算法本身的贡献"从工程差异中剥离出来。

## 1. 算法原理要点

- 纯 BC = ACT 关闭两处算法增量：`use_vae: false`（去 CVAE）+ `chunk_size: 1`
  （去动作分块），每步观测→单步动作直接回归。
- 与 ACT 共享完全相同的：ResNet-18 编码器、观测/动作空间、63 条演示数据、
  归一化与预处理、训练步数/批量/学习率/调度/种子——**唯一变量是算法本身**。
- 逐帧重规划会累积方向抖动（ACT 一次规划整段轨迹无此问题）。

## 2. 关键超参数（`configs/act_push_cube/bc_baseline.yaml`）

| 超参 | 取值 | 说明 |
|---|---|---|
| chunk_size / n_action_steps | 1 / 1 | BC 的定义性配置 |
| use_vae | false | 关闭变分目标 |
| 其余全部 | 与 ACT 最优配置一致 | 保证公平对比 |

## 3. 调参建议

- **不建议单独调优 BC**：它的定位是对照组；若必须用 BC 落地，
  提升 chunk_size 至 4–8（折中）通常优于纯单步。
- 结果解读：BC 42%（旧 30 种子协议）vs ACT 50%（50 固定种子），
  差值即动作分块 + CVAE 的净贡献。

## 4. 复现命令

```bash
python scripts/run.py train --algo bc \
  --config configs/act_push_cube/bc_baseline.yaml --steps 4000 --device cuda
python scripts/run.py eval --checkpoint ${OUTPUTS_DIR}/bc_baseline/checkpoints/004000
```

## 5. 深入阅读

- [ACT与BC定量对比报告](ACT与BC定量对比报告.md)
