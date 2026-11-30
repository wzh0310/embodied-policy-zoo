# -*- coding: utf-8 -*-
"""为混合质量离线数据集采集「中等」与「随机」两类轨迹。

数据源真实性说明
----------------
* 中等轨迹：用视觉 PPO 最优 checkpoint（180 万步）在 PushCube-v0 上做真实
  stochastic rollout。该策略固定场景复核成功率 43.7%，其轨迹代表"中等质量"：
  部分成功、部分失败，正符合离线 RL 对次优数据的需求。
* 随机轨迹：用环境动作空间上的均匀随机策略 rollout，成功率 0%，代表低质量、
  制造分布偏移的数据。

两类都用 84×84 RGB top_cam（train preset gray=False，几何代理渲染 ~513fps；
224×224 完整场景仅 ~7.5fps，慢 68 倍且非必要——符合"先低分辨率"的避坑原则）。
专家数据（原始 224×224）在建集时统一降采样到 84×84，保证三类格式一致。
记录字段与专家 npz 对齐：images / actions / states / rewards / dones。
环境用 obs_mode='rgb'（初始化 offscreen renderer）。策略输入用 preset='train'
（84×84 灰度）手动 4 帧堆叠；存储图像用底层 _offscreen.get_rgb_image
（preset='train', gray=False → 84×84 RGB）；状态用 _get_state()（13 维）。

奖励与终止在环境 step 内直接读取（非事后重算），保证与在线 RL 口径一致。

用法（mujoco 环境）:
    python scripts/collect_offline_rollouts.py --kind medium --n 100 --seed-base 30000
    python scripts/collect_offline_rollouts.py --kind random --n 50 --seed-base 40000
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from envs.paths import setup_sys_path  # noqa: E402

setup_sys_path()
import gymnasium as gym  # noqa: E402
import pushcube_envs  # noqa: E402,F401

VISION_CKPT = "/data/wzh/robot/outputs/ppo_vision/full_2m/checkpoints/vision_ppo_1800000_steps.zip"
GYM_ID = "PushCube-v0"
MAX_STEPS = 50
FRAME_STACK = 4
SEED_BASE_MEDIUM = 30000
SEED_BASE_RANDOM = 40000


def vision_obs(gray):
    """84×84 灰度 (1,84,84) -> 4 帧堆叠 (1,4,84,84) 供 CnnPolicy。"""
    return np.repeat(gray, FRAME_STACK, axis=0)[None]  # (4,84,84) -> (1,4,84,84)


def collect(env, kind, n, seed_base, model=None):
    trajs = []
    n_success = 0
    for i in range(n):
        seed = seed_base + i
        obs, info = env.reset(seed=seed)
        if kind == "medium":
            model.set_random_seed(seed)
            gray = env.unwrapped.get_rgb_image(preset="train")  # (1,84,84) float32
            stack = vision_obs(gray)
        imgs, acts, states, rewards, dones = [], [], [], [], []
        success = False
        for t in range(MAX_STEPS):
            # 84×84 RGB top_cam（train preset gray=False，CHW float32 [0,1]
            # -> HWC uint8，与降采样后的专家数据同格式）
            rgb = env.unwrapped._offscreen.get_rgb_image(
                preset="train", gray=False, camera="top_cam"
            )
            imgs.append((np.clip(rgb, 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0))
            states.append(env.unwrapped._get_state())  # (13,) float32
            if kind == "medium":
                action, _ = model.predict(stack, deterministic=False)
                action = np.asarray(action).reshape(-1)
            else:
                action = np.random.uniform(
                    env.action_space.low, env.action_space.high
                ).astype(np.float32)
            acts.append(action)
            obs, r, term, trunc, info = env.step(action)
            rewards.append(float(r))
            done = bool(term or trunc)
            dones.append(done)
            if info.get("success", False):
                success = True
            if kind == "medium" and not done:
                gray = env.unwrapped.get_rgb_image(preset="train")
                stack = np.concatenate([stack[0, 1:], gray], axis=0)[None]
            if done:
                break
        n_success += int(success)
        trajs.append(
            {
                "images": np.stack(imgs).astype(np.uint8),
                "actions": np.stack(acts).astype(np.float32),
                "states": np.stack(states).astype(np.float32),
                "rewards": np.asarray(rewards, dtype=np.float32),
                "dones": np.asarray(dones, dtype=bool),
                "success": bool(success),
                "seed": int(seed),
            }
        )
        if (i + 1) % 10 == 0 or i == 0:
            print(
                "[COLLECT %s] %d/%d success_so_far=%d" % (kind, i + 1, n, n_success),
                flush=True,
            )
    return trajs, n_success


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=["medium", "random"], required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    seed_base = args.seed_base or (
        SEED_BASE_MEDIUM if args.kind == "medium" else SEED_BASE_RANDOM
    )
    np.random.seed(seed_base)

    env = gym.make(GYM_ID, obs_mode="rgb", rgb_preset="train", disable_env_checker=True)
    model = None
    if args.kind == "medium":
        from stable_baselines3 import PPO

        model = PPO.load(VISION_CKPT, device=args.device)
        model.set_random_seed(seed_base)

    trajs, n_success = collect(env, args.kind, args.n, seed_base, model)
    env.close()

    images = np.concatenate([t["images"] for t in trajs], axis=0)
    actions = np.concatenate([t["actions"] for t in trajs], axis=0)
    states = np.concatenate([t["states"] for t in trajs], axis=0)
    rewards = np.concatenate([t["rewards"] for t in trajs], axis=0)
    dones = np.concatenate([t["dones"] for t in trajs], axis=0)
    lengths = np.asarray([len(t["actions"]) for t in trajs], dtype=np.int64)
    successes = np.asarray([t["success"] for t in trajs], dtype=bool)

    out = (
        Path(args.out)
        if args.out
        else (REPO / "data" / "raw" / ("%s_ppo_rollouts.npz" % args.kind))
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        images=images,
        actions=actions,
        states=states,
        rewards=rewards,
        dones=dones,
        episode_lengths=lengths,
        success=successes,
        seed_base=np.asarray(seed_base),
        source=np.asarray("%s_rollout" % args.kind),
        policy=np.asarray(VISION_CKPT if args.kind == "medium" else "uniform_random"),
    )
    meta = {
        "kind": args.kind,
        "n_traj": len(trajs),
        "n_steps": int(lengths.sum()),
        "success_count": int(n_success),
        "success_rate": round(n_success / len(trajs), 4),
        "seed_base": int(seed_base),
        "out": str(out),
    }
    print("COLLECT_DONE", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
