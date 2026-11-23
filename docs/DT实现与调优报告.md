# Decision Transformer 实现与调优报告

> 合并「DT 核心理论」「模型与训练管线实现」「DT 调优与离线算法横向对比」三份文档。
> DT 把离线 RL 从"值函数/策略优化"视角改写为**序列建模问题**：不估计 Q/V，
> 把轨迹当 token 序列，用 GPT 式 Transformer 自回归地"生成"动作。

---

## 1. 算法原理

### 1.1 离线 RL = 条件序列生成

传统离线 RL（IQL/CQL）：贝尔曼方程学价值 → 提取策略。DT：**把"给定状态要做什么"
变成"给定历史与回报目标，下一个动作是什么"**，直接用 Transformer 拟合，跳过值函数。

一条轨迹展开为 token 序列，每步三元组 `(R̂_t, s_t, a_t)`，其中
`R̂_t = return-to-go (RTG)` 是从 t 开始的未来累计回报。模型自回归预测
`P(a_t | R̂_≤t, s_≤t, a_<t)`。推理时人为指定期望回报目标，模型生成"能达成该回报"的
动作——把策略改进变成**带条件的序列采样**。

### 1.2 与 BC / ACT 的区别

- BC 学 `P(a_t|s_t)` 只能复现平均行为；DT 学 `P(a_t|R̂_t, history)`，RTG 提供
  "想要多好"的信号——这是 DT 能超越平均行为的机制。

| 维度 | ACT | Decision Transformer |
|---|---|---|
| 任务定位 | 模仿学习（复现专家） | 离线 RL（从混合质量数据提炼） |
| 条件变量 | 无显式回报条件 | 显式 return-to-go |
| 输出形式 | 动作分块（一次 K 步） | 自回归单步动作 |
| 主干 | Transformer Encoder（CVAE） | GPT（Decoder，因果掩码） |
| 能否指定"多好" | 不能 | 能（调整 RTG 目标值） |

### 1.3 四个关键技术点

1. **序列组织**：滑窗切长度 K 的片段，三种模态各自过嵌入层 + 时间步嵌入相加；
   teacher forcing + 因果掩码错位预测。
2. **时间步嵌入**：可学习 `nn.Embedding(max_timesteps=50, d)`，让模型知道回合内位置
   （同一状态早期/晚期动作含义不同）。
3. **因果掩码**：标准下三角掩码，预测 t 时刻只能看 ≤t 的 token。
4. **RTG 计算**：`RTG[T]=0; RTG[t]=RTG[t+1]+r_t` 反向累加，训练用真实 RTG，
   推理用 `RTG_t = target_return − 已获累计回报`。数据三档质量
   （expert 5.69 / medium 4.29 / random −3.13）正是"回报条件"的信号来源；
   混合质量奖励口径不完全一致是已知数据局限，如实标注。

序列片段必须来自同一回合内部（回合边界拼接会引入伪时间转移）；
数据加载器 `algos/dt/sequence_dataset.py` 预计算 RTG 数组，惰性切片采样。

---

## 2. 模型实现（`algos/dt/`）

| 产出 | 文件 |
|---|---|
| 因果 Transformer 模型 | `algos/dt/decision_transformer.py` |
| 序列数据加载器 | `algos/dt/sequence_dataset.py` |
| 超参配置 | `algos/dt/dt_push_cube.yaml`（model/data/train/eval 分组，命令行可覆盖） |
| 训练 / 评估脚本 | `algos/dt/train_dt.py` / `eval_dt.py` |

### 2.1 结构要点

- 每步三 token（`R_t, s_t, a_t`），序列长 3K（K 默认 20）；四路嵌入相加：
  回报 `Linear(1,d)`、状态复用公共 256 维编码器 + `Linear(256,d)`、
  动作 `Linear(4,d)`、时间步与序列位置各自 `nn.Embedding`。
- Transformer 层复用 ACT 的层结构（pre-norm、ReLU、dropout），Xavier 初始化；
  仅保留 self-attention + 严格下三角因果掩码；动作回归头末层权重 ×0.01。
- **只在动作位置算损失**（`out[:, 2::3, :]`），MSE 按 padding mask 加权。

### 2.2 防泄漏设计（重点）

直接把 `a_t` 放进动作 token 会通过残差连接"读到答案"形成平凡复制。采用
**teacher-forcing 移位**：动作槽填 `a_{t-1}`（首步填 0），预测目标仍是 `a_t`。
对照实验严格验证（eval 模式、相同输入两次输出差 = 0）：

| 扰动 | 结果 | 判据 |
|---|---|---|
| 把 `a_5` 改成 10，看位置 5 的预测差 | **0.0** | 防泄漏严格成立 |
| 同一扰动看位置 6 的预测差 | **>0**（0.0012） | 因果依赖成立 |

### 2.3 排查修复的两个关键 bug

1. **评估动作槽填错**：原 `act_with_context` 动作槽填 `a[-2]`（链式移位旧占位），
   与训练口径不符 → 改为显式传 `last_action`。
2. **注意力全屏蔽行 NaN**：`key_padding_mask` 用 bool，评估初期有效步少时某些 query
   所有 key 被屏蔽 → `softmax(-inf)` → NaN → 成功率恒 0%（假象）。改为
   **float mask**（有效位 0、padding 位 −1e4），causal mask 同改 float。

修复前成功率全程 0%；修复后同权重立即 10-20%、奖励转正。

---

## 3. 初版验证结果

| 路线 | GPU 训练 | 最佳检查点 | 目标回报 | 成功率（随机起点） | 平均奖励 |
|---|---|---|---|---|---|
| 状态 | 2 万步（batch256，约 5min，GPU 比 CPU 快 ~13 倍） | 20000 步 | 8 | **47%（47/100）** | +4.10 |
| 视觉 | 5000 步（batch32） | 2500 步 | 8 | 33%（10/30） | +2.90 |

视觉路线 5000 步过拟合（成功率降到 15%），2500 步最佳；状态路线 2 万步仍在上升。

---

## 4. 调优实验矩阵

### 4.1 为调优新增的工程能力

1. **动作归一化**（`action_norm`）：按离线数据统计量 z-score 化回归目标
   （实测动作均值偏移明显，dim0 均值 0.67），推理端透明反归一化；`action_std`
   做 `clip(1e-3)` 防方差塌陷除零。
2. **预训练编码器迁移 + 冻结微调**：复用 IQL 视觉编码器权重（键名与 NatureCNN
   一致直接迁移），先冻结主干 N 步再解冻。
3. **灵活超参覆盖**：`--K`、层数、隐藏维度、`--qualities`、`--gamma`、
   `--action-norm`、`--target-return` 均可命令行覆盖。
4. **最优权重自动保存** + **向后兼容加载**（旧权重自动退化为不归一化）。
5. **视觉数据加载加速**：视觉帧预缓存 float32 [0,1] + 向量化批量切片，
   单步采样 ~0.9s → ~0.04s。

### 4.2 状态路线 5 组实验（2 万步）

| 实验 | 数据 | K | 容量 | MSE 终值 | 训练内成功率（峰值→末值） |
|---|---|---|---|---|---|
| e20_norm | expert | 20 | d128/3层 | 1e-5 | 15% → 0% |
| em20_norm | expert+medium | 20 | d128/3层 | ~1e-4 | 20% → 20% |
| mix20_norm | 混合 | 20 | d128/3层 | ~1e-3 | **40% → 20%** |
| e30_big | expert | 30 | d256/3层 | 1e-5 | 30% → 15% |

**关键现象：过拟合**。纯专家/大容量实验 MSE 降到 1e-5（几乎逐条记忆动作），成功率
却持续下滑——DT 作为监督学习在仅约 1132 条专家序列上会记忆动作；混合数据增加状态
覆盖缓解过拟合。稳定性：全程梯度范数 0.1–1.3，配合裁剪与动作归一化无梯度爆炸。

### 4.3 视觉路线：冻结有用、微调有害

- 编码器迁移成功（8 键对齐），冻结 879008 参数；
- 冻结期（0–8000 步）成功率 10% → 30%（step6000 最优）；
- **解冻微调后（8000–12000 步）反而回落 20% → 10%**。

**结论：对小数据任务，预训练视觉编码器"冻结有用、微调有害"**——微调破坏了
已适配本任务的视觉特征。

---

## 5. 目标回报标定（DT 的关键特性）

DT 以 RTG 为条件，target_return 对性能影响极大，必须单独标定
（`algos/dt/sweep_target.py`）：

**状态 baseline（100 回合）**：

| target | 4 | 5 | 6 | 7 | **8** | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|
| 成功率 | 22% | 45% | 35% | 15% | **52%** | 40% | 30% | 10% |

最优 `target=8`（52%）。注意训练内评估曾用 target=11 全程仅 0–20%，**严重低估**
模型能力——模型学到的 RTG 分布集中在 5–8，用 11 条件会外推失败。

**mix20 调优权重（30 回合）**：target 5/6/7/8 → 30%/**40%**/37%/43%；
**视觉冻结微调权重（30 回合）**：target 5/6/7/8/9 → 13%/17%/17%/**23%**/20%。

---

## 6. IQL 与 DT 统一横向对比

评估标准完全一致：随机起点（±3cm）、seed=0、100 回合、50 步上限、确定性策略；
DT 取各自标定最优 target。

| 算法/配置 | 观测 | 目标回报 | 成功率 | 平均奖励 | 平均步数 |
|---|---|---|---|---|---|
| **IQL-expert状态** | state | - | **55% (55/100)** | +5.078 | 40.0 |
| **DT-状态mix20调优** | state | 8.0 | **55% (55/100)** | **+5.334** | 41.9 |
| DT-状态baseline | state | 8.0 | 47% (47/100) | +4.098 | 42.0 |
| DT-视觉baseline | vision | 7.0 | 18% (18/100) | +1.108 | 46.9 |
| DT-视觉冻结微调 | vision | 8.0 | 11% (11/100) | +0.229 | 47.6 |

**关键结论**：混合数据调优的 DT 状态路线达 55%，追平 IQL，平均奖励略高；
相较 baseline 47% 提升 8pp——"混合数据缓解过拟合 + 目标回报正确标定 + 早停"组合有效。
视觉路线冻结微调（11%）反而不如 baseline（18%），再次印证微调有害。

训练稳定性对比：

| 维度 | IQL | DT |
|---|---|---|
| 收敛稳定性 | 损失平稳，早停 1w 步即最优 | 训练内成功率早峰后降，小数据易过拟合 |
| 对数据质量敏感 | expert-only 最佳 | 混合数据最佳（缓解记忆） |
| 对超参敏感 | τ/β 中等 | 目标回报极其敏感（10%–52% 波动） |
| 视觉特征 | 预训练编码器可用 | 冻结尚可，微调有害 |

实用建议：状态路线 IQL 与 DT 调优版相当，IQL 训练更稳定、DT 平均奖励略高且具备
回报条件泛化能力；**用 DT 务必标定 target_return 并早停**。

---

## 7. 问题修复记录

1. 旧权重加载不兼容（新增 `action_mean/std` 缓冲区）：`load()` 用 `strict=False` +
   白名单，旧权重自动退化为不归一化。
2. 训练内评估目标误导（target=11 低估）：训练评估与最优权重选择改用标定后的 target。
3. 视觉训练卡顿：定位为遗留 web 服务占用 CPU + 视觉采样未向量化 → 清理进程 + 预缓存。
4. 梯度爆炸：动作归一化 + 梯度裁剪 + std 下限解决。

---

## 8. 最优权重与复现

最优权重（`outputs/`，受 .gitignore 约束）：

- DT 状态调优最优：`outputs/dt/tune_state/mix20_norm/best_model.pt`（55%）
- DT 状态 baseline：`outputs/dt/dt_state_gpu_v2/final_model.pt`（target=8，47–52%）
- DT 视觉 baseline：`outputs/dt/dt_vision_gpu_v2/checkpoints/dt_2500.pt`（18%）
- DT 视觉调优最优：`outputs/dt/tune_vision/v_pre_frozen/best_model.pt`

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
# 状态路线训练（GPU，2 万步约 5 分钟）
OMP_NUM_THREADS=4 python algos/dt/train_dt.py --obs-type state \
    --max-steps 20000 --batch-size 256 --device cuda --eval-randomize-start
# 独立评估（target-return 必须标定，状态路线最优约 8）
python algos/dt/eval_dt.py --ckpt <final_model.pt> --episodes 100 \
    --target-return 8 --randomize-start --record-trace --out dt_eval.json
# 目标回报标定
python algos/dt/sweep_target.py --ckpt <model.pt> --targets 4 5 6 7 8 9 10 11 \
    --episodes 40 --randomize-start --out <sweep.json>
# 视觉预训练冻结微调
OMP_NUM_THREADS=1 python -u algos/dt/train_dt.py --obs-type vision --device cuda \
    --max-steps 12000 --batch-size 64 --K 20 --target-return 8 \
    --freeze-encoder-steps 8000 --action-norm \
    --pretrained-encoder /data/wzh/robot/outputs/iql/baseline_vision_v2/final_model.pt \
    --out-dir /data/wzh/robot/outputs/dt/tune_vision/v_pre_frozen
```
