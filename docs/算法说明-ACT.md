# 算法说明：ACT（Action Chunking Transformer）

> 一句话定位：**视觉模仿学习的最优实现**——CVAE 风格的条件变分 + 长动作分块，
> 一次前向规划整段轨迹，是本任务上固定场景成功率最高的算法（50 种子协议 50%，峰值 60%）。

## 1. 算法原理要点

- **CVAE 变分目标**：训练时把专家动作序列编码为隐变量 z（`use_vae: true`），
  推理时 z 取先验均值，让模型学会"从观测重建专家轨迹分布"而非死记单条轨迹。
- **动作分块（chunk_size）**：单次前向输出 chunk_size 步动作并连续执行
  （`n_action_steps`），大幅抑制逐帧重规划的累积抖动——这是相对 BC 的核心增益来源。
- **视觉编码器**：ResNet-18（ImageNet 预训练）+ transformer 编码/解码器；
  观测为 `observation.state` + `observation.images.main`。
- 实现基于 LeRobot 0.7.0 定制版，经适配器 `common/adapters/act_adapter.py` 接入统一接口。

## 2. 关键超参数（最优配置 `configs/act_push_cube/ablation/chunk40.yaml`）

| 超参 | 取值 | 说明 |
|---|---|---|
| chunk_size / n_action_steps | 40 / 40 | 分块上界探针；20–40 区间均优（见消融报告） |
| optimizer_lr | 1e-5 | **任务卡的 1e-4 已证伪**，1e-4/3e-4/5e-4 全部更低 |
| optimizer_weight_decay | 1e-4 | |
| batch_size | 32 | 16→32 提升梯度稳定性 |
| steps | 4000 | 训练步数（约数分钟级） |
| scheduler | cosine + warmup 100 | |
| image_transforms | **关闭** | 图像增强已证伪：完整训练 30%→13.3% |
| 数据 | 63 条宽偏移专家演示 | 数据分布对齐评估偏移是对症杠杆 |
| seed | 1000 | |

## 3. 调参建议（按收益排序）

1. **数据分布对齐优先于一切**：失败分析显示 95% 失败为推偏/方向不准，根因是
   训练数据起点范围窄于评估随机偏移；扩充宽偏移成功样本到 63 条后成功率直接抬升。
2. **学习率往低了调**：本任务 1e-5 显著优于 1e-4/3e-4/5e-4（lr 消融报告）。
3. **chunk_size 20–40 最优**：过小退化向 BC，过大开环漂移（见 ACT 动作分块消融报告）。
4. **图像增强先证伪再用**：小数据下增强引入的方差可能弊大于利。

## 4. 复现命令

```bash
python scripts/run.py train --algo act \
  --config configs/act_push_cube/ablation/chunk40.yaml --steps 4000 --device cuda
python scripts/run.py eval --checkpoint ${OUTPUTS_DIR}/act_chunk40/checkpoints/004000
```

## 5. 深入阅读

- [ACT适配与踩坑指南](ACT适配与踩坑指南.md) / [ACT调优与失败分析](ACT调优与失败分析.md)
- [ACT动作分块消融报告](ACT动作分块消融报告.md) / [数据量消融实验报告](数据量消融实验报告.md)
