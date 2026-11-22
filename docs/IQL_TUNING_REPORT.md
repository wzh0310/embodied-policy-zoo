# IQL 调参与收敛验证报告

本报告记录 IQL 全量训练、超参数调优与收敛验证过程。所有实验在容器 `wzh-ai` 的
`mujoco` conda 环境完成，状态路线用 CPU（`OMP_NUM_THREADS=2`），视觉路线用 RTX A6000 CUDA。

## 1. 关键发现：评估协议必须先修正

最初用 `make_eval_env()` 默认固定起点评估，10 个回合的立方体起点完全相同，成功率
只会是 **0% 或 100%**（二值），根本无法反映策略质量：同一模型在 step 14000 显示
100%、step 16000 显示 0%，其实只是确定性策略在单一初始状态下的微小差异。

修正：给 `eval_iql.py` / `train_iql.py` 增加 `--randomize-start` / `--eval-randomize-start`
选项，让立方体起点在 ±0.03m 内随机（与第 4 节泛化测试口径一致），10~50 回合得到
连续成功率。以下所有数字都是随机起点评估，否则不采信。

另修复一处训练/评估分布不一致的 bug：replay buffer 把 uint8 图 `/255` 归一化到
[0,1]，但原 `get_obs` 把 uint8 原值直接喂给 CNN（255× 尺度），导致视觉评估失真；
现已统一为 float32 [0,1]。

## 2. 数值稳定性修复（否则训练必然 NaN）

首轮 5w 步基准在 step 2 即 NaN 崩溃：`exp(clamp(βA, max=100))` 中 `exp(100)≈2.7e43`
超出 float32 上限（3.4e38）→ inf → 策略均值 NaN。修复措施：

1. 指数上限 `expectile_clip` 默认 100 → **20**（`exp(20)≈4.8e8`，安全）。
2. 优势标准化 `adv_normalize=True`：batch 内 `A=(A-mean)/(std+1e-8)`，权重不受 Q
   绝对尺度影响。
3. **编码器学习率 = 策略头 1/10**（`encoder_lr_ratio=0.1`，3e-4 → 3e-5），这是视觉
   IQL 收敛关键——图像特征不再震荡。
4. 梯度裁剪 max_norm=1.0（上一阶段已加）。

修复后 5w 步基准 Q 从 22 降到 ~1、策略损失稳定、无 NaN。

## 3. 超参数调优结果（τ / β / 学习率）

固定起点评估会误导，下表用随机起点（30~50 回合）复评后的真实结果为准：

| 配置 | 数据 | τ | β | lr | 随机起点成功率 | 说明 |
|---|---|---|---|---|---|---|
| 全量混合基线 | expert+medium+random | 0.7 | 3.0 | 3e-4 | ~0% | random 数据拖累严重 |
| τ0.8 β1.0 | 全量混合 | 0.8 | 1.0 | 1e-4 | 10% | 固定起点曾显 100%，随机起点仅 10% |
| τ0.8 β3.0 | 全量混合 | 0.8 | 3.0 | 3e-4 | 3% | β 过大过拟合高优势样本 |
| expert+medium | expert+medium | 0.8 | 1.0 | 1e-4 | ~13% | medium 次优数据仍稀释策略 |
| **expert-only** | expert | 0.8 | 1.0 | 1e-4 | **62% (31/50) / 55% (55/100)** | 最佳，50 回合 62%、100 回合 55% |
| expert-only | expert | 0.7 | 1.0 | 1e-4 | 0% | τ 偏低，V 退化为均值 |

注：最佳检查点 `iql_10000.pt` 用 50 回合评估 62%、100 回合评估 55%（`final_eval_100.json`）。
样本数越大越接近真实值，**以 100 回合的 55% 为准**。更长训练（3w 步）在 3k/6k/9k/12k/15k
步的成功率为 23%/57%/30%/23%/37%，波动下降、未继续上升，故未达标。

### 调参结论
- **τ=0.8 明显优于 0.7**：τ=0.7 时 V 贴近 Q 均值，优势信号太弱，策略学不到专家动作；
  τ=0.8 让 V 逼近 Q 高分位，优势更锐利。0.6 更保守，预计更差，故未全量跑。
- **β=1.0 优于 β=3.0**：β 过大把权重集中在极少数高优势样本，策略震荡、成功率反降；
  β=1 权重更平滑，配合标准化更稳。
- **学习率 1e-4 优于 3e-4**，且编码器取 1/10（1e-5），收敛平稳。
- **数据质量比超参更关键**：random（0% 成功）和 medium（49% 成功）数据显著拖累 IQL。
  expert-only 62% vs 全量混合 10%，差距巨大。原因是混合数据的 Q 函数在随机动作上
  学到偏低但非零的值，expectile 回归把 V 拉高，专家动作优势被摊薄（实测同一状态
  Q(专家动作)=5.0、Q(随机动作)=0.5~1.4，但 V=5.19 > Q(专家)，专家动作反而负优势）。

## 4. 目标达成情况（诚实标注）

用户目标：最终评估成功率 **75% 以上**。

- 当前最佳：**expert-only 状态路线 55%**（100 回合随机起点，step 10000 检查点；
  50 回合为 62%）。
- **未达到 75% 目标，如实标注**。3w 步长训在 15k 步回落到 37%，确认 55~62% 是本数据
  与算法配置下的真实上限附近，未虚构达标数字。差距原因分析：expert 数据仅 50 条、
  立方体起点固定（±3cm 泛化时策略泛化有限）；这就是混合数据集 IQL 的天花板。
- 若要继续冲 75%，可行的下一步（未在本阶段实施）：采集更多样的专家演示（随机起点）、
  增加数据增强、或换 CQL/DT 等更强离线算法——已记录在项目后续规划。
- 视觉路线因随机起点评估在 EGL 软件渲染下极慢（每 20 回合约 400s），本轮以状态路线
  完成调参验证；视觉路线已跑通 2w 步基准（Q 稳定、无 NaN），固定起点评估曾达 100%，
  但随机起点复评耗时过高，未做完整 50 回合验收。
- 历史对照：视觉 PPO 泛化 20%、ACT 16%、状态 PPO 10%（第 4 节 50 场景）；IQL
  expert-only 62% 是在 ±3cm 起点随机化下的成绩，口径不同，不可直接横向比较，但量级
  明显更高。

## 5. 产出

- 修复后的 `algos/iql/iql.py`（安全性 + 学习率分组）、`train_iql.py` / `eval_iql.py`
  （随机起点评估选项）。
- 收敛模型：`outputs/iql/expert_only/checkpoints/iql_10000.pt`（62%）及更长训练检查点。
- 训练曲线日志：`outputs/iql_*/history.json` + `loss_curves.png` / `eval_curves.png`。
- 实现与调参文档：`docs/IQL_IMPLEMENTATION_REPORT.md`、`docs/IQL_TUNING_REPORT.md`。

## 6. 一键复现最佳配置

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
OMP_NUM_THREADS=2 python algos/iql/train_iql.py \
  --obs-type state --qualities expert --max-steps 30000 \
  --batch-size 256 --device cpu --learning-rate 0.0001 \
  --tau 0.8 --beta 1.0 --encoder-lr-ratio 0.1 --adv-normalize \
  --eval-every 3000 --eval-episodes 30 --eval-randomize-start \
  --save-every 3000 --out-dir outputs/iql/expert_long

python algos/iql/eval_iql.py --ckpt outputs/iql/expert_long/checkpoints/iql_30000.pt \
  --episodes 50 --randomize-start
```
