# -*- coding: utf-8 -*-
"""IQL 策略在 MuJoCo PushCube 环境中的评估与检查点加载。

复用 utils/evaluate.py 的口径：固定回合数统计成功率、平均回合奖励、平均步数。
训练时每 1000 步调用 :func:`evaluate_iql` 记录性能曲线；也可命令行独立评估
一个检查点：

    python algos/iql/eval_iql.py --ckpt <checkpoint.pt> --episodes 10

动作口径：策略输出 [-1,1] 归一化动作，按数据集 meta 的 low/high 反归一化到环境
原生动作空间（位置增量 ±0.02m，gripper 0/1）。视觉路线取 84×84×3 top_cam
RGB（与训练集同分布），状态路线取 13 维 state。
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# 先设渲染环境变量，再导入 torch / gym，规避软件 EGL 与 CNN 初始化冲突
from envs.paths import setup_sys_path, renderer_env  # noqa: E402
for _k, _v in renderer_env().items():
    os.environ.setdefault(_k, _v)
setup_sys_path()

import torch  # noqa: E402  先于环境渲染
import gymnasium as gym  # noqa: E402
import pushcube_envs  # noqa: E402,F401  触发 gym 注册

from algos.iql.iql import IQLAgent  # noqa: E402
from data.offline_dataset import load_meta  # noqa: E402

GYM_ID = "PushCube-v0"
META = load_meta()
ACT_LOW = np.asarray(META["action"]["low"], dtype=np.float32)
ACT_HIGH = np.asarray(META["action"]["high"], dtype=np.float32)


def denorm_action(a):
    """[-1,1] -> 环境原生动作：low + (a+1)/2*(high-low)。"""
    a = np.asarray(a, dtype=np.float32).reshape(-1)
    return ACT_LOW + (a + 1.0) * 0.5 * (ACT_HIGH - ACT_LOW)


def get_obs(env, obs_type):
    """取与训练数据同分布的观测。"""
    if obs_type == "state":
        return np.asarray(env.unwrapped._get_state(), dtype=np.float32)
    # 视觉：84×84×3 top_cam RGB uint8（与离线数据集一致），评估侧归一化由 agent 完成
    rgb = env.unwrapped._offscreen.get_rgb_image(
        preset="train", gray=False, chw=False, normalize=False,
        camera="top_cam")
    return np.asarray(rgb, dtype=np.uint8)


def make_eval_env(obs_type):
    return gym.make(GYM_ID, obs_mode="rgb" if obs_type == "vision" else "state",
                    disable_env_checker=True)


def evaluate_iql(agent, env, n_episodes=10, seed=0, max_steps=50,
                 deterministic=True):
    """跑 n_episodes 个回合，返回成功率 / 平均奖励 / 平均步数。"""
    rewards, lengths, successes = [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_reward, steps, success = 0.0, 0, False
        for _ in range(max_steps):
            a = agent.act(get_obs(env, agent.obs_type),
                          deterministic=deterministic)
            obs, r, term, trunc, info = env.step(denorm_action(a))
            ep_reward += float(r)
            steps += 1
            success = bool(info.get("success", False)) or success
            if term or trunc:
                break
        rewards.append(ep_reward)
        lengths.append(steps)
        successes.append(success)
    return {
        "n_episodes": n_episodes,
        "deterministic": deterministic,
        "success_rate": round(float(np.mean(successes)), 4),
        "success_count": int(np.sum(successes)),
        "mean_episode_steps": round(float(np.mean(lengths)), 2),
        "mean_episode_reward": round(float(np.mean(rewards)), 4),
        "std_episode_reward": round(float(np.std(rewards)), 4),
    }


def load_agent(ckpt_path, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return IQLAgent.load(ckpt_path, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    agent = load_agent(args.ckpt)
    env = make_eval_env(agent.obs_type)
    metrics = evaluate_iql(agent, env, args.episodes, args.seed,
                           deterministic=not args.stochastic)
    env.close()

    print("=" * 60)
    print("IQL 评估: %s | %d 回合" % (Path(args.ckpt).name, args.episodes))
    print("  成功率       : %.0f%% (%d/%d)" % (
        100 * metrics["success_rate"], metrics["success_count"], args.episodes))
    print("  平均回合步数 : %.2f" % metrics["mean_episode_steps"])
    print("  平均回合奖励 : %.4f +/- %.4f" % (
        metrics["mean_episode_reward"], metrics["std_episode_reward"]))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        print("  结果已写入: %s" % out)


if __name__ == "__main__":
    main()
