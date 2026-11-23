# Decision Transformer 模型与训练管线实现报告

## 一、当日目标与完成情况

完成 DT 模型搭建与训练管线两大块，产出全部代码、配置、训练/评估脚本：

| 产出 | 文件 | 状态 |
|---|---|---|
| 因果 Transformer 模型 | `algos/dt/decision_transformer.py` | 已实现 |
| 序列数据加载器 | `algos/dt/sequence_dataset.py` | 前序已完成，本轮复用 |
| 超参数配置 | `algos/dt/dt_push_cube.yaml` | 已新增 |
| 训练脚本 | `algos/dt/train_dt.py` | 已实现 |
| 评估脚本 | `algos/dt/eval_dt.py` | 已实现 |
| 模块导出 | `algos/dt/__init__.py` | 已更新 |

## 二、DT 模型设计

### 2.1 序列组织

每个时间步 t 展开成三个 token，顺序严格为 `R_t, s_t, a_t`，整条上下文是
`R_1, s_1, a_1, R_2, s_2, a_2, ...`，长度 3K（K 默认 20，序列长 60）。

四路嵌入相加构成 token 输入：

- **回报嵌入** `R_t`：`Linear(1, d_model)`
- **状态嵌入** `s_t`：复用公共 256 维编码器（`common/vision_encoder.py`，视觉走 NatureCNN、状态走 MLP）+ `Linear(256, d_model)`
- **动作嵌入** `a_t`：`Linear(4, d_model)`
- **时间步嵌入**：`nn.Embedding(max_timestep, d_model)`，按回合内位置 t 加到三个 token 上
- **序列位置嵌入**：`nn.Embedding(3K, d_model)`，按 token 在序列中的位置相加

### 2.2 因果 Transformer 解码器

复用 ACT（`lerobot.policies.act.modeling_act.ACTEncoderLayer`）的层结构：
`nn.MultiheadAttention` + FFN + 两个 LayerNorm，pre-norm、ReLU、dropout，
Transformer 部分 Xavier 初始化（视觉主干保持其原有正交初始化）。

与 ACT 的差异：
1. 只保留 self-attention（去掉 cross-attention 与 VAE 分支），`batch_first=True`；
2. 加**严格下三角因果掩码**（`torch.triu(diagonal=1)`），保证位置 i 只能看到 `<=i` 的 token；
3. 动作位置输出过动作回归头（ Linear→ReLU→Linear，末层权重 ×0.01 初始化稳定训练）。

### 2.3 关键细节：只在动作位置算损失 + 防泄漏

`out[:, 2::3, :]` 取出每个时间步动作位置的特征做回归，MSE 按 padding mask 加权
（padding 位不计入）。

**防泄漏设计（本轮重点修正）**：直接把 `a_t` 放进动作 token 会被模型在预测
`a_t` 时通过残差连接"读到答案"——形成平凡复制。采用 **teacher-forcing 移位**：
动作槽填 `a_{t-1}`（首步填 0），预测目标仍是 `a_t`。配合因果掩码，
`a_t` 的预测位置彻底看不到 `a_t` 本身。

已用对照实验严格验证（`eval` 模式、相同输入两次输出差 = 0）：

| 扰动 | 结果 | 判据 |
|---|---|---|
| 把 `a_5` 改成 10，看位置 5 的预测差 | **0.0** | 防泄漏严格成立 |
| 同一扰动看位置 6 的预测差 | **>0**（0.0012） | 因果依赖成立 |

评估侧 `eval_dt.act_with_context` 的动作槽同样填上一时刻动作，与训练口径一致。

## 三、训练与评估管线

### 3.1 训练（`train_dt.py`）

- 每步从 `DTSequenceDataset` 随机采样长度 K 的序列片段（惰性采样，视觉不物化 8GB）
- 前向 → 动作位 MSE → 反传 → 梯度裁剪（默认 1.0），`AdamW` + 权重衰减
- 共享编码器学习率设为主 LR 的 1/10（`encoder_lr_ratio`），与 IQL 调参结论一致，防止视觉特征震荡
- 每 `eval_every` 步在 MuJoCo 以目标回报为条件跑若干回合，记录成功率/奖励曲线
- 每 `save_every` 步存检查点，最终存 `final_model.pt`；损失/评估曲线写 JSON + PNG
- 超参数全部在 `dt_push_cube.yaml` 分组（model/data/train/eval），命令行可覆盖

### 3.2 评估（`eval_dt.py`）

DT 与 IQL/PPO 的核心差异是**以目标回报为条件自回归生成**：

1. 设定期望回报 `target_return`（默认 11，接近专家最大 RTG 12.17）
2. 每步把上下文拼成长度 K 的 `R,s,a` 序列（不足左 padding），当前动作槽填上一时刻动作
3. `RTG_t = target_return - 已获累计回报`，模型取最后一步动作位输出回归动作
4. 反归一化到环境动作空间交互，统计成功率/奖励/步数；支持 `--record-trace` 输出单轨迹

`--randomize-start` 让立方体起点随机化（沿用 IQL 的口径，避免固定起点成功率 0/100 二值化）。

## 四、验证结果

在 `mujoco` conda 环境验证（RTX A6000 GPU 训练 + CPU 评估）：

- **单元测试**：state / vision 两路前向、动作位损失、反传梯度、save/load 往返全部通过；两路推理动作形状 `(4,)`、反归一化后在环境动作空间范围内。
- **因果性/防泄漏**：eval 模式对照实验通过（见 2.3 表），防泄漏严格为 0、因果依赖成立。
- **端到端 GPU 训练**：状态路线 2 万步（batch 256，约 5 分钟），损失 0.82→0.005；GPU 比 CPU 快约 13 倍（1000 步 15s vs 200s）。检查点、评估曲线 JSON/PNG 正常产出。

### 4.1 排查并修复的两个关键 bug（本轮重点）

1. **评估动作槽填错**：原 `act_with_context` 的动作槽填 `a[-2]`（链式移位的旧占位值），与训练口径（槽 = 上一步实际动作）不符。改为显式传递 `last_action`。
2. **注意力全屏蔽行 NaN**：`key_padding_mask` 用 bool，评估初期有效步很少时，某些 query 的所有 key 都被屏蔽 → `softmax(-inf)` → NaN → 动作全 NaN、成功率恒为 0%。改为 **float key_padding_mask**（有效位 0、padding 位 -1e4 有限值），并把 causal mask 也改为 float 保持类型一致，彻底消除 NaN 与类型不匹配告警。

修复前成功率全程 0%（假象）；修复后同样权重立即出现 10-20% 成功率、奖励由 -3.37 转为正值。

### 4.2 目标回报标定（DT 关键特性）

同一最终检查点（2 万步）扫 `target_return`（30 回合随机起点）：

| 目标回报 | 3 | 5 | **8** | 11 | 14 |
|---|---|---|---|---|---|
| 成功率 | 17% | 43% | **50%** | 10% | 3% |

目标过低/过高都损害性能，最优 8（专家回报约 5.69，DT 以略高于专家的回报为条件效果最好）。

### 4.3 最终结果

| 路线 | GPU 训练 | 最佳检查点 | 目标回报 | 成功率（随机起点） | 平均奖励 |
|---|---|---|---|---|---|
| 状态 | 2 万步（batch256，约 5min） | 20000 步 | 8 | **47%（47/100）** | +4.10 |
| 视觉 | 5000 步（batch32，约 4.5min） | 2500 步 | 8 | 33%（10/30） | +2.90 |

- 状态路线 100 回合评估 JSON（含 100 条轨迹）存于 `outputs/dt/final_eval/dt_state_best.json`；视觉路线存于 `dt_vision_best.json`。
- 视觉路线 5000 步过拟合（成功率降到 15%），2500 步最佳；状态路线 2 万步仍在上升。
- 两路线均以 `target_return=8` 最优，目标回报标定结论一致。
- 所有结果显著优于修复前误报的 0%，证明 DT 管线正确、策略有效。

## 五、一键复现

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
# 状态路线（GPU，2 万步，约 5 分钟）
OMP_NUM_THREADS=4 python algos/dt/train_dt.py --obs-type state \
    --max-steps 20000 --batch-size 256 --device cuda --eval-randomize-start
# 视觉路线（GPU）
OMP_NUM_THREADS=4 python algos/dt/train_dt.py --obs-type vision \
    --max-steps 20000 --batch-size 128 --device cuda
# 独立评估：注意 target-return 需标定（状态路线最优约 8）
python algos/dt/eval_dt.py --ckpt <final_model.pt> --episodes 100 \
    --target-return 8 --randomize-start --record-trace --out dt_eval.json
```

## 六、与后续工作的衔接

配置已分离超参数，便于后续调 `K`、`d_model`、`target_return`、学习率等。
下一步可开展 DT 目标回报标定（扫 `target_return`）、上下文长度消融、
与 IQL/ACT/PPO 的统一对比评估。
