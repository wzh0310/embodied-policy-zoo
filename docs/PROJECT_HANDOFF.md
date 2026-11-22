# 具身智能策略库 · 工作交接文档

> 项目：embodied-policy-zoo（具深智能 · push_cube 具身策略基准）
> 本文档面向**接手工作的开发者/新环境**：从这里可以恢复全部上下文并继续推进。
> 最后更新：随 v0.7.0 提交（统一接口迁移对齐 + 对比实验框架）。

## 1. 项目是什么

在 `push_cube`（Panda 机械臂推立方体）任务上建设**多算法具身策略库**并做科学横向对比。
覆盖 5 类算法 / 7 条路线：

| 算法 | 生态 | 观测 | 环境 |
|---|---|---|---|
| IQL（离线 RL） | 自研 PyTorch | 状态/视觉 | conda `mujoco` |
| Decision Transformer | 自研 PyTorch | 状态/视觉 | conda `mujoco` |
| PPO（在线 RL） | SB3 | 状态/视觉(4帧堆叠) | conda `mujoco` |
| ACT | LeRobot 0.7.0 定制版 | 视觉+状态 | conda `lerobot` |
| BC（=chunk1 的 ACT） | LeRobot | 视觉+状态 | conda `lerobot` |

任务环境：`PushCube-v0`（gym 注册），动作 4 维末端笛卡尔增量，观测 13 维状态
或 84×84 图像（几何代理离屏渲染，~482fps）。

## 2. 环境与访问

* **算力主机**：`ssh wzh-ai`（A6000 48G GPU / 250G 内存 / 8.8T 盘）。
* **代码**：`/data/wzh/robot/embodied-policy-zoo`（git 仓库，**只提交不 push**）。
* **兄弟仓库**：`/data/wzh/robot/mujoco-studio-lab`（环境适配层：envs/、paths、渲染）。
* **产物**：`/data/wzh/robot/outputs/`（权重/日志/评估 JSON，被 gitignore，不入库）。
* **离线数据**：仓库内 `data/offline_pushcube.hdf5`（expert 50 / medium 100 / random 50 条）。
* **conda 环境**：`mujoco`（自研算法+SB3）、`lerobot`（ACT/BC）。两环境都需
  `MUJOCO_GL=egl`（离屏渲染）。
* 新机器恢复：clone 仓库 + 两个 conda 环境 + `data/` 数据 + `outputs/` 权重
  （权重量大，按需同步关键 checkpoint，见 §5 清单）。

## 3. 版本历史（git tag）

| tag | 内容 |
|---|---|
| v0.3.0-offline-rl | IQL 实现 |
| v0.4.0-dt | DT 实现 |
| v0.5.0-dt-tuned | DT 调优 + IQL/DT 统一对比（DT 调优 55% 追平 IQL） |
| v0.6.0-unified-policy | BasePolicy 抽象基类 + 6 适配器 + 统一 CLI/配置/日志 |
| v0.7.0-unified-migration | 全算法接口迁移对齐 + 对比实验框架 + 基准首轮结果 |

## 4. 统一接口（当前架构，必读）

* **BasePolicy**（`common/base_policy.py`）：强制 `train`（classmethod）/
  `predict` / `save` / `load` / `eval`。`eval` 返回 `EvalMetrics`（字段全算法一致）。
* **统一观测契约**：`predict` 接收 `get_unified_obs` 输出的
  `dict{"state": (13,) float32, "image": HWC float32 [0,1] or None}`；
  输出环境原生动作 `(4,)`。`rollout/evaluate`（`common/eval_utils.py`）统一传 dict。
* **工厂**：`common.registry.make_policy(algo, ckpt, **kw)`；统一 CLI：
  `python scripts/eval_unified.py --algo iql|dt|ppo|act|bc --ckpt <path> ...`。
* **统一配置**：`configs/policies/*.yaml`（model/data/train/eval 分层）。
* **统一日志**：`common/logger.py` → `history.json`（step/loss/eval/grad_norm）。
* **适配器**（`common/adapters/`）：各算法薄封装，不改原入口；LeRobot/SB3
  依赖延迟导入。有状态策略（DT 上下文 / ACT chunk / 视觉 PPO 帧栈）覆写 `reset()`。
* **训练入口**：`<Adapter>.train(**kwargs)` 类级调用，kwargs 按 snake→kebab
  透传（PPO 按脚本白名单过滤；列表自动展开 nargs="+"；ACT 用 subprocess）。

## 5. 关键产物路径（权重）

```
outputs/iql/expert_only/checkpoints/iql_10000.pt        # IQL-state 最优 (55%)
outputs/dt/tune_state/mix20_norm/best_model.pt          # DT-state 调优 (55%, target=8)
outputs/dt/dt_vision_gpu_v2/checkpoints/dt_2500.pt      # DT-vision (20%, target=7)
outputs/act_push_cube_final/checkpoints/004000          # ACT-vision 最优 (33%)
outputs/bc_baseline/checkpoints/004000                  # BC-vision (26%)
outputs/benchmarks/ppo_state_full/ppo_state_s0/final_model.zip   # PPO-state 50万步 (17%)
outputs/ppo_vision/full_2m/final_model.zip              # PPO-vision 200万步 (0%)
outputs/benchmarks/                                     # 三组基准实验结果
outputs/benchmarks/sample_efficiency/{iql,dt}_{10,30,100}/final_model.pt
```

## 6. 基准结果（统一口径：±3cm 随机起点 / seed 0 / 100 回合 / 确定性）

| 算法 | 成功率 | 平均奖励 | 备注 |
|---|---|---|---|
| IQL-state | **55%** | +5.078 | 离线 RL，纯专家数据 |
| DT-state-tuned | **55%** | +5.334 | 混合数据 + 动作归一化，target=8 |
| ACT-vision | 33% | — | 修复 state 填零口径 bug 后 |
| BC-vision | 26% | — | 与 ACT 同架构 chunk=1 |
| DT-vision | 20% | +1.1 | target=7 |
| PPO-state (50万步) | 17% | — | 在线 RL 样本效率低 |
| PPO-vision (200万步) | 0% | — | 标准奖励下未收敛 |

**泛化性**（成功率随起点偏移 ±1/2/3cm）：IQL 96→76→62%（衰减明显）；
DT-state 56→48→48%（平坦稳健）；PPO 均 0。

**样本效率**（离线重训 2 万步，10/30/100 条子集）：IQL 13/17/47%（单调上升）；
DT 13/50/20%——DT 在 30 条反超 100 条，是 **target_return 需按数据规模重新标定**
的信号（已知 DT 对 RTG 标定极敏感）。

## 7. 已固化的关键结论

1. DT 小数据严重过拟合；混合数据增加状态覆盖是关键。
2. 预训练视觉编码器"冻结有用、微调有害"（冻结期 30% → 解冻后回落）。
3. DT 的 target_return 必须标定（训练内 eval 用 target=11 会严重低估）。
4. 在线 PPO 在本任务样本效率远低于离线方法；视觉 PPO 标准奖励 200 万步 0%。
5. 统一观测 dict 改造零口径偏差（IQL/DT 复评与历史完全一致）。

## 8. 项目约定（务必遵守）

* **git 只 commit 不 push**。
* **文档/代码/提交信息不得出现周次字样**（按周编号的日期字样，历史已全部清除）。
* 产物不入库（outputs/ 已 gitignore）；报告写 `docs/`，README 同步章节。
* 中文文档；报告内数字必须标注评估口径（回合数/seed/起点范围）。
* 调试训练**必须显式传 `--out-dir`**（曾因默认路径覆盖丢失 PPO 权重）。

## 9. 已知坑（新环境必读）

1. **兄弟仓库包遮蔽**：studio 的 `setup_sys_path()` 会把 mujoco-studio-lab 插到
   sys.path 最前。其同名 `utils`（缺 evaluate.py）、`scripts/eval_act.py`、
   `envs`（普通包）会遮蔽本仓同名物。对策已固化：本仓 `envs/__init__.py` 存在
   （勿删）、`scripts/train.py` 强制 REPO 置 sys.path 最前、
   `ppo_adapter._repo_first`、ACT 适配器自带加载逻辑（不走 scripts.eval_act）。
2. **runpy × DataLoader spawn**：LeRobot 训练的 DataLoader 用 spawn worker，
   需 re-import `__main__`；禁止用 runpy 执行训练（挂起），ACT 适配器已改 subprocess。
3. **LeRobot 推理接口**：ACT 用 `policy.select_action(batch)`（forward 是训练
   前向会崩）；回合开始调 `policy.reset()`。
4. lerobot 环境已装 h5py（eval_utils 需要）；ACT/BC 评估必须在 lerobot 环境。
5. 视觉 PPO 观测 = 84×84 灰度 CHW [0,1] + 4 帧堆叠；统一观测给的是彩色 HWC，
   适配器用 luma（0.299/0.587/0.114）无损恢复（proxy 场景三通道相等）。

## 10. 下一步工作建议

1. **ACT/BC 统一 CLI 端到端补验**：`scripts/eval_unified.py --algo act/bc` 已可用
   （适配器 load 修复后），建议补 30 回合×3 seed 验收。
2. **样本效率补点**：DT 各规模档做 target_return 标定扫描（`algos/dt/sweep_target.py`）；
   可选加 200 条（全量）档位。
3. **泛化性实验 lerobot 侧**：`run_benchmarks.py --suite generalization --only ACT BC`
   在 lerobot 环境跑（ACT/BC 尚未跑三档偏移）。
4. **视觉 PPO 改进**：标准奖励 0% → 尝试 guided reward（`--guided-reward`，
   state 版已验证有效果）或加大 ent_coef。
5. **报告整合**：把 `outputs/benchmarks/` 三个 summary.md 汇总进
   `docs/COMPARISON_REPORT.md`，更新 README 第 11 节数字。
6. 在线/离线混合（IQL+n step return / DT+在线微调）为后续方向。

## 11. 快速命令速查

```bash
# 环境
ssh wzh-ai && cd /data/wzh/robot/embodied-policy-zoo
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco   # 或 lerobot

# 统一评估（任一算法同一条命令）
python scripts/eval_unified.py --algo iql \
  --ckpt /data/wzh/robot/outputs/iql/expert_only/checkpoints/iql_10000.pt \
  --episodes 100 --randomize-start --out /tmp/eval.json
# dt 需加 --target-return 8；ppo 加 --obs-type state|vision

# 批量基准
python scripts/run_benchmarks.py --suite performance --episodes 100   # ACT/BC 用 lerobot 环境
python scripts/run_benchmarks.py --suite generalization --episodes 50
python scripts/run_benchmarks.py --suite sample_efficiency --train-steps 20000

# 接口测试
python test_unified.py                 # 14 项接口回归（mujoco）
python test_train_smoke.py             # 4 算法 100 步训练+评估（mujoco）
python test_train_smoke_act.py         # ACT/BC（lerobot）

# 数据子集
python data/make_subset.py --sizes 10 30 100
```

详细设计文档：`docs/POLICY_INTERFACE_DESIGN.md`（接口）、
`docs/COMPARISON_EXPERIMENT_PLAN.md`（实验方案）、
`docs/DT_TUNING_AND_COMPARISON_REPORT.md`（DT 调优）、
`README.md`（总览，第 10/11 节为最新架构与实验）。
