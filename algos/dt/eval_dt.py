# -*- coding: utf-8 -*-
"""Decision Transformer 在 MuJoCo PushCube 中的评估与检查点加载。

DT 与 IQL/PPO 的关键差异：策略以 **目标回报 (return-to-go)** 为条件，
自回归地生成动作。流程：

1. 设定期望回报 ``target_return``（通常取专家最大 RTG）。
2. 每步把当前上下文拼成长度 K 的三元组序列 ``R,s,a``（不足 K 则左侧 padding）。
   当前步的动作槽填入**上一时刻动作**（训练分布是真实动作，比填 0 更接近）。
3. 模型取最后一步动作位置的输出回归动作 -> 反归一化 -> 与环境交互。
4. 追加 (RTG_t, s_t, a_t, t) 到上下文，RTG_t = target_return - 已获累计回报。

命令行：
    python algos/dt/eval_dt.py --ckpt <ckpt.pt> --episodes 30 --randomize-start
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

# 渲染环境变量须在 torch / gym 之前设置
from envs.paths import setup_sys_path, renderer_env  # noqa: E402

for _k, _v in renderer_env().items():
    os.environ.setdefault(_k, _v)
setup_sys_path()

import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
import pushcube_envs  # noqa: E402,F401

from algos.dt.decision_transformer import DecisionTransformer  # noqa: E402
from data.offline_dataset import load_meta  # noqa: E402
from utils.actions import denormalize_action, normalize_action  # noqa: E402

GYM_ID = "PushCube-v0"
META = load_meta()
ACT_LOW = np.asarray(META["action"]["low"], dtype=np.float32)
ACT_HIGH = np.asarray(META["action"]["high"], dtype=np.float32)


def denorm_action(a):
    """[-1,1] -> 环境原生动作。"""
    return denormalize_action(a, ACT_LOW, ACT_HIGH)


def get_obs(env, obs_type):
    """取与训练数据同分布的观测（视觉 float32 [0,1] NHWC）。"""
    if obs_type == "state":
        return np.asarray(env.unwrapped._get_state(), dtype=np.float32)
    rgb = env.unwrapped._offscreen.get_rgb_image(
        preset="train", gray=False, chw=False, normalize=False, camera="top_cam"
    )
    return np.asarray(rgb, dtype=np.float32) / 255.0


def make_eval_env(obs_type, randomize_start=False, start_xy_range=0.03):
    return gym.make(
        GYM_ID,
        obs_mode="rgb" if obs_type == "vision" else "state",
        randomize_start=randomize_start,
        start_xy_range=start_xy_range,
        disable_env_checker=True,
    )


def load_agent(ckpt_path, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return DecisionTransformer.load(ckpt_path, device=device)


def act_with_context(model, ctx, obs, rtg_now, step, last_action):
    """用左 padding 上下文自回归预测动作，并把这一步写回上下文。

    ctx: dict(states/actions/rtg/timesteps/mask)，各为 (K,...) 的 numpy 数组。
    last_action: 上一步**实际执行**的动作 (action_dim,)，首步为 None。
    关键：训练时动作槽填 a_{t-1}（真实上一动作），预测 a_t；评估必须一致——
    当前步的动作槽填上一时刻实际执行的动作，而非链式移位的旧占位值。
    """
    s = np.concatenate((ctx["states"][1:], obs[None]), axis=0)
    # 动作槽 = 上一步实际执行的动作；首步填 0
    slot = (
        last_action
        if last_action is not None
        else np.zeros(model.action_dim, dtype=np.float32)
    )
    a = np.concatenate(
        (ctx["actions"][1:], np.asarray(slot, dtype=np.float32)[None]), axis=0
    )
    r = np.concatenate(
        (ctx["rtg"][1:], np.array([[rtg_now]], dtype=np.float32)), axis=0
    )
    t = np.concatenate((ctx["timesteps"][1:], np.array([step], dtype=np.int64)), axis=0)
    m = np.concatenate((ctx["mask"][1:], np.array([1.0], dtype=np.float32)), axis=0)
    ctx.update(states=s, actions=a, rtg=r, timesteps=t, mask=m)
    return model.get_action(s, a, r, t, m)


def evaluate_dt(
    model,
    env,
    n_episodes=10,
    target_return=11.0,
    seed=0,
    max_steps=50,
    record_trace=False,
):
    """跑 n_episodes 个回合，返回成功率/奖励/步数统计（可附单条轨迹）。"""
    K = model.K
    rewards, lengths, successes, traces = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        # 空上下文：全 0，mask=0（padding）
        if model.obs_type == "vision":
            s0 = np.zeros((K, 84, 84, 3), dtype=np.float32)
        else:
            s0 = np.zeros((K, model.config.get("state_dim", 13)), dtype=np.float32)
        ctx = dict(
            states=s0,
            actions=np.zeros((K, model.action_dim), dtype=np.float32),
            rtg=np.zeros((K, 1), dtype=np.float32),
            timesteps=np.zeros(K, dtype=np.int64),
            mask=np.zeros(K, dtype=np.float32),
        )
        ep_reward, steps, success, trace = 0.0, 0, False, []
        last_action = None
        for step_i in range(max_steps):
            rtg_now = target_return - ep_reward
            a_norm = act_with_context(
                model, ctx, get_obs(env, model.obs_type), rtg_now, step_i, last_action
            )
            obs, r, term, trunc, info = env.step(denorm_action(a_norm))
            last_action = np.asarray(a_norm, dtype=np.float32)  # 供下一步填动作槽
            ep_reward += float(r)
            steps += 1
            success = bool(info.get("success", False)) or success
            if record_trace:
                trace.append(
                    {
                        "step": step_i,
                        "reward": round(float(r), 4),
                        "rtg": round(float(rtg_now), 4),
                        "action": np.round(a_norm, 4).tolist(),
                    }
                )
            if term or trunc:
                break
        rewards.append(ep_reward)
        lengths.append(steps)
        successes.append(success)
        if record_trace:
            traces.append(trace)
    out = {
        "n_episodes": n_episodes,
        "target_return": target_return,
        "success_rate": round(float(np.mean(successes)), 4),
        "success_count": int(np.sum(successes)),
        "mean_episode_steps": round(float(np.mean(lengths)), 2),
        "mean_episode_reward": round(float(np.mean(rewards)), 4),
        "std_episode_reward": round(float(np.std(rewards)), 4),
    }
    if record_trace:
        out["traces"] = traces
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--target-return", type=float, default=11.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--randomize-start", action="store_true")
    ap.add_argument("--start-xy-range", type=float, default=0.03)
    ap.add_argument("--record-trace", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, ckpt = load_agent(args.ckpt, args.device)
    env = make_eval_env(model.obs_type, args.randomize_start, args.start_xy_range)
    metrics = evaluate_dt(
        model,
        env,
        args.episodes,
        args.target_return,
        args.seed,
        args.max_steps,
        args.record_trace,
    )
    env.close()

    print("=" * 60)
    print(
        "DT 评估: %s | %d 回合 | 目标回报 %.1f | step %s"
        % (
            Path(args.ckpt).name,
            args.episodes,
            args.target_return,
            ckpt.get("step", "?"),
        )
    )
    print(
        "  成功率       : %.0f%% (%d/%d)"
        % (100 * metrics["success_rate"], metrics["success_count"], args.episodes)
    )
    print("  平均回合步数 : %.2f" % metrics["mean_episode_steps"])
    print(
        "  平均回合奖励 : %.4f +/- %.4f"
        % (metrics["mean_episode_reward"], metrics["std_episode_reward"])
    )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print("  结果已写入: %s" % out)


if __name__ == "__main__":
    main()
