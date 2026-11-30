# -*- coding: utf-8 -*-
"""统一评估工具：从 IQL/DT 的 eval 脚本抽离的公共逻辑。

提供：
* ``make_eval_env`` —— 统一评估环境构建（随机起点口径）
* ``get_obs``        —— 统一观测提取（state 13 维 / vision 84×84×3 float[0,1]）
* ``denorm_action``  —— [-1,1] 归一化动作 -> 环境原生动作
* ``rollout``        —— 通用单回合 rollout，接受一个 ``act_fn(obs)->action``
* ``evaluate``       —— 跑 n 回合返回统一指标 dict

所有适配器复用这些函数，保证评估口径完全一致（随机起点、奖励、步数、成功判定）。
"""

import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# 渲染环境变量先于 gym/torch 导入（规避软件 EGL 与 CNN 初始化冲突）
from envs.paths import setup_sys_path, renderer_env  # noqa: E402

for _k, _v in renderer_env().items():
    os.environ.setdefault(_k, _v)
setup_sys_path()

import gymnasium as gym  # noqa: E402
import pushcube_envs  # noqa: E402,F401  触发 gym 注册

from data.offline_dataset import load_meta  # noqa: E402
from utils.actions import denormalize_action, normalize_action  # noqa: E402

GYM_ID = "PushCube-v0"
_META = load_meta()
ACT_LOW = np.asarray(_META["action"]["low"], dtype=np.float32)
ACT_HIGH = np.asarray(_META["action"]["high"], dtype=np.float32)

_OBS_TYPES = ("state", "vision")


def _check_obs_type(obs_type: str) -> str:
    """校验 obs_type 取值，拼错立即报错而不是静默走 vision 分支。"""
    if obs_type not in _OBS_TYPES:
        raise ValueError("obs_type 必须是 %s 之一，得到 %r" % (_OBS_TYPES, obs_type))
    return obs_type


def denorm_action(a: np.ndarray) -> np.ndarray:
    """[-1,1] -> 环境原生动作 low + (a+1)/2*(high-low)。"""
    return denormalize_action(a, ACT_LOW, ACT_HIGH)


def norm_action(a: np.ndarray) -> np.ndarray:
    """环境原生动作 -> [-1,1]（供把 SB3 动作喂给统一口径时反向对齐）。"""
    return normalize_action(a, ACT_LOW, ACT_HIGH, clip=False)


def seed_everything(seed: int) -> None:
    """统一随机种子：python random / numpy / torch（如可用）。

    对比实验公平性要求所有算法在同一 seed 下使用相同的随机流，
    因此任何训练或评估入口都应先调用本函数。
    """
    import random

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_obs(env: Any, obs_type: str) -> np.ndarray:
    """取与训练数据同分布的观测。视觉为 HWC float32 [0,1]，状态为 13 维向量。"""
    if _check_obs_type(obs_type) == "state":
        return np.asarray(env.unwrapped._get_state(), dtype=np.float32)
    rgb = env.unwrapped._offscreen.get_rgb_image(
        preset="train", gray=False, chw=False, normalize=False, camera="top_cam"
    )
    return np.asarray(rgb, dtype=np.float32) / 255.0


def get_unified_obs(env: Any, obs_type: str) -> Dict[str, Optional[np.ndarray]]:
    """统一观测契约：所有算法的 predict/act_fn 都接收同一结构。

    返回 dict::

        {
          "state": np.float32 (13,),          # 本体状态（所有算法可用）
          "image": HWC float32 [0,1] or None, # 84x84 彩色图（vision 算法用）
        }

    说明：
    * ``image`` 是彩色 proxy 场景渲染。proxy 场景三通道相等（本质灰度），
      各适配器可无损地从中恢复训练口径（如视觉 PPO 的 luma 灰度 + 帧堆叠）。
    * state-only 算法忽略 image；vision 算法同时消费 image + state，
      保证 observation.state 不再缺失（修复 ACT 填零的口径偏差）。
    """
    state = np.asarray(env.unwrapped._get_state(), dtype=np.float32)
    if _check_obs_type(obs_type) == "state":
        return {"state": state, "image": None}
    image = get_obs(env, "vision")
    return {"state": state, "image": image}


def make_eval_env(
    obs_type: str, randomize_start: bool = False, start_xy_range: float = 0.03
) -> gym.Env:
    """统一评估环境：随机起点开关决定是否为±range 连续成功率口径。"""
    _check_obs_type(obs_type)
    return gym.make(
        GYM_ID,
        obs_mode="rgb" if obs_type == "vision" else "state",
        randomize_start=randomize_start,
        start_xy_range=start_xy_range,
        disable_env_checker=True,
    )


def rollout(
    env: Any,
    act_fn: Callable[[Dict[str, Any]], np.ndarray],
    obs_type: str,
    seed: int = 0,
    max_steps: int = 50,
    on_reset: Optional[Callable[[], None]] = None,
    record_frames: bool = False,
):
    """单回合 rollout。``act_fn`` 接收 :func:`get_unified_obs` 输出的统一 dict
    （{"state": (13,), "image": HWC float[0,1] or None}），返回环境原生动作。

    ``on_reset`` 用于有状态策略（DT/ACT/PPO 帧栈）在回合开始清理状态。
    """
    if max_steps < 1:
        raise ValueError("max_steps 必须 >= 1，得到 %d" % max_steps)
    if on_reset is not None:
        on_reset()
    obs, _ = env.reset(seed=seed)
    ep_reward, steps, success = 0.0, 0, False
    frames = []
    for _ in range(max_steps):
        if record_frames:
            frames.append(
                env.unwrapped._offscreen.get_rgb_image(
                    preset="train",
                    gray=False,
                    chw=False,
                    normalize=False,
                    camera="top_cam",
                )
            )
        action = act_fn(get_unified_obs(env, obs_type))
        obs, r, term, trunc, info = env.step(np.asarray(action, dtype=np.float32))
        ep_reward += float(r)
        steps += 1
        success = bool(info.get("success", False)) or success
        if term or trunc:
            break
    return {"reward": ep_reward, "steps": steps, "success": success, "frames": frames}


def evaluate(
    env: Any,
    act_fn: Callable[[Dict[str, Any]], np.ndarray],
    obs_type: str,
    n_episodes: int = 10,
    seed: int = 0,
    max_steps: int = 50,
    on_reset=None,
    on_episode_end: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """跑 n_episodes 回合，返回统一指标字典（与 EvalMetrics 字段一致）。

    评估前统一设置全局随机种子（random/numpy/torch），确保各算法在同一
    seed 下可复现、可横向对比。
    """
    if n_episodes < 1:
        raise ValueError("n_episodes 必须 >= 1，得到 %d" % n_episodes)
    if max_steps < 1:
        raise ValueError("max_steps 必须 >= 1，得到 %d" % max_steps)
    seed_everything(seed)
    rewards, lengths, successes = [], [], []
    for ep in range(n_episodes):
        result = rollout(
            env,
            act_fn,
            obs_type,
            seed=seed + ep,
            max_steps=max_steps,
            on_reset=on_reset,
        )
        rewards.append(result["reward"])
        lengths.append(result["steps"])
        successes.append(result["success"])
        if on_episode_end is not None:
            on_episode_end(result)
    return {
        "n_episodes": n_episodes,
        "success_rate": round(float(np.mean(successes)), 4),
        "success_count": int(np.sum(successes)),
        "mean_episode_steps": round(float(np.mean(lengths)), 2),
        "mean_episode_reward": round(float(np.mean(rewards)), 4),
        "std_episode_reward": round(float(np.std(rewards)), 4),
        "deterministic": True,
    }
