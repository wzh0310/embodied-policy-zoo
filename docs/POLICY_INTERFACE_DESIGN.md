# 统一策略接口与公共工具设计文档

## 一、目标与背景

项目内共存 6 类算法，原有入口各不相同，横向对比要为每个算法写一套评估脚本：

| 算法 | 生态 | 原加载方式 | 原推理特点 |
|---|---|---|---|
| ACT | LeRobot | `make_policy` + pre/post processor | 动作分块 chunk |
| BC | LeRobot | 同 ACT | 单步动作 |
| 状态 PPO / 视觉 PPO | SB3 | `PPO.load(zip)` | 视觉需 4 帧堆叠 |
| IQL | 自研 | `IQLAgent.load` | `act()` 输出 [-1,1] |
| Decision Transformer | 自研 | `DecisionTransformer.load` | 需滚动上下文 + target_return |

本轮定义 `BasePolicy` 抽象基类，让所有算法对外呈现**完全一致**的接口，并抽离公共工具、统一日志规范。

## 二、BasePolicy 接口契约

`common/base_policy.py` 定义抽象基类，强制五个方法：

```python
class BasePolicy(ABC):
    algorithm: str          # 算法标识
    obs_type: str           # "state" | "vision"

    @abstractmethod
    def train(self, config=None, **kwargs): ...      # 启动训练
    @abstractmethod
    def predict(self, state, deterministic=True): ...# 单步推理 -> 环境原生动作
    @abstractmethod
    def save(self, path): ...                        # 权重保存
    @classmethod @abstractmethod
    def load(cls, path, **kwargs): ...               # 权重加载
    @abstractmethod
    def eval(self, env, n_episodes, **kwargs): ...   # 评估 -> EvalMetrics
```

**统一约定**：

1. `predict(state)` 接收环境原始观测（state 13 维 / vision 84×84×3 uint8 HWC），内部完成预处理、设备搬运、动作反归一化，输出**环境原生动作** (4,)。调用方无需知道各算法动作口径差异。
2. `eval()` 统一返回 `EvalMetrics` 数据类，字段完全一致：`algorithm / n_episodes / success_rate / success_count / mean_episode_reward / std_episode_reward / mean_episode_steps / deterministic / extra`。可直接横向对比。
3. 有状态策略覆写 `reset()`：DT 清滚动上下文、ACT 清动作分块、PPO 清帧栈。`eval()` 每回合开始自动调用，杜绝回合间状态泄漏。
4. `extra` 字段承载算法特有信息（DT 的 target_return、traces），不破坏统一表格字段。

## 三、适配器实现（适配器模式，不改原算法）

`common/adapters/` 为 6 个算法各提供薄适配器：

- `IQLPolicy`：包装 `IQLAgent.act()` + `denorm_action`，复用统一 rollout。
- `DTPolicy`：维护 K 步滑动上下文，逐步调用 `act_with_context`；`eval` 直接调 `evaluate_dt` 保证与历史口径一致。
- `PPOPolicy`：包装 SB3 `predict`（原生输出环境动作，无需反归一化）。
- `ACTPolicy`：缓存动作分块，按步弹出；LeRobot 依赖延迟导入。
- `BCPolicy`：继承 ACTPolicy，强制 chunk=1。

**关键设计：延迟导入**。ACT/BC 依赖独立的 `lerobot` conda 环境，若模块顶层 import 会让整个 registry 在 mujoco 环境下崩溃。因此所有重依赖都推迟到 `load()`/`predict()` 调用时导入，registry 本身只做延迟 `importlib`。

## 四、工厂与统一 CLI

`common/registry.py` 提供 `make_policy(algo, ckpt)` / `list_policies()`，延迟加载适配器。

`scripts/eval_unified.py` 让所有算法用同一条命令评估：

```bash
python scripts/eval_unified.py --algo iql --ckpt <path.pt> \
    --episodes 100 --randomize-start --out eval.json
python scripts/eval_unified.py --algo dt --ckpt <path.pt> \
    --target-return 8 --episodes 100 --randomize-start
python scripts/eval_unified.py --algo ppo --ckpt <path.zip> --episodes 30
```

## 五、统一配置格式

`configs/policies/` 下每个算法一份默认 yaml，统一分层：`model` / `data` / `train` / `eval`。
`common/config.py` 提供：

- `load_config(name_or_path)`：支持算法名或路径，展开 `${STUDIO_LAB_ROOT}` / `${OUTPUTS_DIR}` / `${REPO_ROOT}` 占位符。
- `override(cfg, [("model.K", 30)])`：点路径覆盖嵌套字段。
- `parse_sets(["a.b=1"])`：解析命令行 `--set` 覆盖，含字面量推断。

6 份默认配置：`iql.yaml` / `dt.yaml` / `ppo_state.yaml` / `ppo_vision.yaml` / `act.yaml` / `bc.yaml`。

## 六、公共工具模块

| 模块 | 职责 |
|---|---|
| `common/vision_encoder.py`（已有） | NatureCNN 视觉编码器、状态编码器、Q/V/策略头，跨算法统一复用 |
| `common/eval_utils.py`（新） | 抽离 IQL/DT 评估公共逻辑：`make_eval_env` / `get_obs` / `denorm_action` / `rollout` / `evaluate` |
| `common/logger.py`（新） | 统一训练日志 `TrainingLogger`：结构化 `history.json`（step/loss/eval/grad_norm）+ 文本日志 |
| `common/visualization.py`（新） | 统一绘图：`plot_success_curves` / `plot_reward_curves`，直接读 `history.json` |
| `common/config.py`（新） | 配置加载/覆盖/占位符展开 |
| `common/registry.py`（新） | 策略工厂 |

**统一日志规范**：每条 step 记录 `{algo, step, loss:{...}, grad_norm, eval:{...}, elapsed}`；
所有算法 `history.json` 字段一致，可视化工具无需为任何算法特判。

## 七、验证结果

单元测试 14 项全部通过（`test_unified.py`）：抽象方法强制、配置加载/覆盖/字面量、registry 工厂、
IQL/DT/PPO 适配器 load+predict 形状与有限性、BasePolicy 类型检查。

端到端统一 CLI 验证（同一命令、统一输出格式）：

| 命令 | 输出 |
|---|---|
| `--algo iql --episodes 10 --randomize-start` | IQL-state 40% (+2.823) |
| `--algo dt --target-return 8 --episodes 10` | DT-state 50% (+4.627) |
| `--algo ppo --episodes 10` | PPO-state 0% (-2.120，quickcheck 权重) |

日志器 + 可视化工具联调通过：`history.json` 字段为 `[step, loss, eval, grad_norm]`，曲线图正常产出。

## 八、兼容性

- **不改动任何原算法入口**：适配器是新增薄封装，原 `train_iql.py` / `eval_dt.py` / `eval_act.py` 等保持不变。
- **评估口径与历史一致**：统一评估复用原有 `get_obs` / `denorm_action` / 成功判定逻辑，旧结果可直接对照。
- **`__init__.py` 增量导出**：`common` 包新增导出不覆盖原有编码器符号。
