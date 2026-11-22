# 离线/在线算法对比实验方案

## 1. 目标

在统一策略接口（`common/base_policy.py`）之上，围绕具身策略的三类核心维度
开展科学、公平的横向对比，产出可直接引用的基准数字与结论。

## 2. 统一实验协议（公平性保障）

| 项目 | 约定 |
|---|---|
| 环境 | `PushCube-v0`（同一 gym 注册、同一奖励与成功判定） |
| 观测 | `common.eval_utils.get_unified_obs`：`dict{"state": (13,), "image": HWC [0,1]}` |
| 随机种子 | 评估 `seed=0`（回合种子 = seed+ep）；训练 `seed=0`；`seed_everything` 统一 random/numpy/torch |
| 起点 | 评估统一开启随机起点（连续偏移，幅度见各实验） |
| 策略模式 | 确定性预测（`deterministic=True`） |
| 回合上限 | 50 步 |
| 评估入口 | 每算法统一 `BasePolicy.eval(env, n_episodes, seed)`，返回 `EvalMetrics` |

## 3. 算法阵容与收敛权重

| 标识 | 算法 | 观测 | 权重 | 备注 |
|---|---|---|---|---|
| IQL-state | IQL | 状态 | `outputs/iql/expert_only/checkpoints/iql_10000.pt` | 纯专家数据 2 万步 |
| DT-state-tuned | Decision Transformer | 状态 | `outputs/dt/tune_state/mix20_norm/best_model.pt` | 混合数据 + 动作归一化，target=8 |
| DT-vision | Decision Transformer | 视觉 | `outputs/dt/dt_vision_gpu_v2/checkpoints/dt_2500.pt` | target=7 |
| ACT-vision | ACT (LeRobot) | 视觉 | `outputs/act_push_cube_final/checkpoints/004000` | chunk20 + 增强最优配置 |
| BC-vision | 行为克隆 (LeRobot) | 视觉 | `outputs/bc_baseline/checkpoints/004000` | 与 ACT 同架构同数据，chunk=1 |
| PPO-state | PPO (SB3) | 状态 | `outputs/ppo_300k/.../ppo_state_100000_steps.zip` | 在线，10 万步 checkpoint |
| PPO-vision | PPO (SB3 Cnn+4 帧) | 视觉 | `outputs/ppo_vision/full_2m/final_model.zip` | 在线 |

## 4. 三组对比实验

### E1 性能对比（`--suite performance`）

* 设置：全量数据收敛权重，随机起点 ±3cm，100 回合，seed 0。
* 指标：平均成功率、平均回合奖励、平均回合步数。
* 产出：`outputs/benchmarks/performance/summary.md` + results.json。
* 参考基线（此前统一评估）：IQL-state 55%、DT-state-tuned 55%、
  DT-vision 18%；ACT/BC/PPO 为本次新增同口径数字。

### E2 样本效率对比（`--suite sample_efficiency`）

* 离线算法（IQL / DT）：数据规模 10 / 30 / 100 条回合
  （`data/make_subset.py` 按质量比例 1:2:1 无放回抽取，seed 0 可复现），
  其余超参与全量训练一致，各训 2 万步后统一评估 ±3cm / 30 回合。
* 在线算法（PPO）：从训练内 eval 曲线读取达到目标性能（成功率 ≥40%）
  所需环境交互步数；状态 PPO 全量 50 万步、视觉 PPO 200 万步。
* 产出：成功率 vs 数据规模曲线（离线）、成功率 vs 交互步数曲线（在线）。

### E3 泛化性对比（`--suite generalization`）

* 设置：起点随机偏移 ±1cm / ±2cm / ±3cm 三档（训练分布为 ±3cm 收集，
  偏移越小越接近训练分布内插，越大越考验外推）。
* 指标：各算法成功率随偏移幅度的下降斜率（±3cm 相对 ±1cm 的绝对/相对降幅）。
* 产出：`outputs/benchmarks/generalization/summary.md`。

## 5. 执行方式

```bash
# 性能对比（约 20 分钟，含 ACT/BC 渲染评估）
python scripts/run_benchmarks.py --suite performance --episodes 100

# 泛化性对比（3 档 × 7 算法，约 1 小时）
python scripts/run_benchmarks.py --suite generalization --episodes 50

# 样本效率（离线重训 6 组 × 2 万步，GPU 约 2 小时）
python scripts/run_benchmarks.py --suite sample_efficiency --train-steps 20000
```

在线 PPO 正式基准训练（本轮启动、后台长跑）：

```bash
python algos/ppo/train_state_ppo.py --total-timesteps 500000 \
    --out-dir /data/wzh/robot/outputs/benchmarks/ppo_state_full \
    --name ppo_state_s0 --seed 0 --device cpu
python algos/ppo/train_vision_ppo.py --total-timesteps 2000000 \
    --out-dir /data/wzh/robot/outputs/benchmarks/ppo_vision_full \
    --seed 0 --device cuda
```

## 6. 注意事项

* ACT/BC 评估须在 lerobot conda 环境（依赖延迟导入）；其余算法 mujoco 环境。
* PPO-vision 的帧堆叠由适配器内部维护（`PPOPolicy.reset` 每回合清空），
  与训练的 VecFrameStack 口径一致（luma 灰度无损恢复，proxy 场景三通道相等）。
* 样本效率实验每档独立输出目录 + history.json，保证曲线可复现。
* 训练类调试务必显式传 `--out-dir`，避免覆盖历史产物（已有教训）。
