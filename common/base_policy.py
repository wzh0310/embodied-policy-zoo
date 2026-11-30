# -*- coding: utf-8 -*-
"""统一策略基类与评估数据契约（跨算法对外接口一致）。

设计目标
--------
项目内共存 6 类算法：ACT / BC（LeRobot 生态，带 pre/post processor）、
状态 PPO / 视觉 PPO（SB3）、IQL / Decision Transformer（自研 PyTorch）。
它们原有的加载与推理入口各不相同，导致横向对比要为每个算法写一套评估脚本。

本模块定义 :class:`BasePolicy` 抽象基类，强制所有策略实现同一组方法：

* ``train()``              —— 启动训练循环
* ``predict(state)``       —— 单步推理，输出**环境原生动作** (action_dim,)
* ``save(path)`` / ``load(path)`` —— 权重存取
* ``eval(env, n_episodes)``—— 环境评估，返回统一的 :class:`EvalMetrics`

配套约定
--------
* 所有算法的 ``eval`` 都返回 :class:`EvalMetrics`，字段完全一致，可直接横向对比。
* ``predict`` 统一接收**观测 dict**（由 :func:`common.eval_utils.get_unified_obs`
  从环境原始观测构造）::

      {"state": np.float32 (13,),           # 本体状态，所有算法可用
       "image": HWC float32 [0,1] or None}  # 84x84 彩色图，vision 算法用

  为兼容 state-only 场景，也直接接受 np.ndarray（视为 state 字段）。
  策略内部自行完成预处理、设备搬运、动作反归一化，输出**环境原生动作**
  np.ndarray (action_dim,) float32。
* 随机性统一：训练/评估入口应先调用 :func:`common.eval_utils.seed_everything`，
  保证同 seed 下各算法随机流一致，对比实验公平可复现。
* 有状态策略（DT 需滚动上下文、ACT 需动作分块、视觉 PPO 需帧堆叠）在
  ``reset()`` 中清理回合状态，``eval`` 每回合开始自动调用，保证回合间不泄漏。

适配器见 ``common/adapters/``，工厂见 ``common/registry.py``。
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class EvalMetrics:
    """统一评估指标契约：所有算法 eval() 返回同一结构。

    核心字段与历史评估脚本（utils/evaluate.py、eval_iql、eval_dt）保持一致，
    便于旧结果直接对照；额外信息放 ``extra`` 不破坏表格字段。
    """

    algorithm: str
    n_episodes: int
    success_rate: float
    success_count: int
    mean_episode_reward: float
    std_episode_reward: float
    mean_episode_steps: float
    deterministic: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """把策略配置序列化为可写入 JSON 的字典。

        Returns:
            dict: 扁平化的配置字典。"""
        return asdict(self)

    def __str__(self) -> str:
        return "%s | 成功 %.0f%% (%d/%d) | 奖励 %+.3f±%.3f | 步数 %.1f" % (
            self.algorithm,
            100 * self.success_rate,
            self.success_count,
            self.n_episodes,
            self.mean_episode_reward,
            self.std_episode_reward,
            self.mean_episode_steps,
        )


class BasePolicy(ABC):
    """策略统一接口。子类需声明 ``algorithm`` / ``obs_type`` 并实现四个抽象方法。"""

    #: 算法标识（用于日志与对比表），子类必须覆盖
    algorithm: str = "BasePolicy"
    #: 观测类型 "state" 或 "vision"，子类必须覆盖
    obs_type: str = "state"

    # ---------- 必须由子类实现的核心接口 ----------
    @classmethod
    @abstractmethod
    def train(cls, config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:
        """启动训练循环（类级入口：训练不依赖已加载的权重实例）。

        所有超参经 ``config`` dict 或 kwargs 传入（snake_case，自动转为
        ``--kebab-case`` 透传给各算法训练脚本）。返回产物目录路径。
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, state: Any, deterministic: bool = True) -> np.ndarray:
        """单步推理：统一观测 dict（或 np.ndarray 视为 state）-> 环境原生动作
        (action_dim,) float32。"""
        raise NotImplementedError

    @abstractmethod
    def save(self, path: str) -> None:
        """保存模型权重/策略到 ``path``（文件由子类决定扩展名）。"""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str, **kwargs) -> "BasePolicy":
        """从 ``path`` 加载策略，返回已 eval 模式的实例。"""
        raise NotImplementedError

    @abstractmethod
    def eval(self, env: Any, n_episodes: int = 10, **kwargs) -> EvalMetrics:
        """在 ``env`` 上评估 n_episodes 回合，返回统一 :class:`EvalMetrics`。"""
        raise NotImplementedError

    # ---------- 可选钩子：有状态策略覆写 ----------
    def reset(self) -> None:
        """回合开始时清理内部状态（DT 上下文 / ACT 分块 / PPO 帧栈）。默认空。"""
        return None

    def set_eval(self) -> None:
        """切换到评估模式（默认空，torch 策略可覆写）。"""
        return None

    # ---------- 公共能力 ----------
    def describe(self) -> Dict[str, Any]:
        """返回策略的简短描述，供实验报告与日志使用。

        Returns:
            dict: 含算法名与关键超参数的字典。"""
        return {"algorithm": self.algorithm, "obs_type": self.obs_type}
