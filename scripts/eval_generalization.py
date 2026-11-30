# -*- coding: utf-8 -*-
"""统一泛化性评估：同一组场景分别测试 ACT / 状态 PPO / 视觉 PPO。

统一性保证
----------
* 场景：三组读取同一份 generalization_scenes.json，场景顺序与参数逐字节一致
* 步数：每场景最多 50 步（与既有训练 / 评估口径一致）
* 成功：立方体中心到「当前场景目标」距离 < 0.03 m（目标位置不再硬编码）
* 动作：每场景由 scene_id 派生固定种子，按各算法历史有效口径采样，可复现
* 输出：统一结构的逐场景原始 JSON，便于横向对比与二次统计

运行（各算法在对应 conda 环境执行）
----------------------------------
mujoco:  python scripts/eval_generalization.py --algo state_ppo --scenes ... --checkpoint ... --out ...
mujoco:  python scripts/eval_generalization.py --algo vision_ppo --scenes ... --checkpoint ... --out ...
lerobot: python scripts/eval_generalization.py --algo act --scenes ... --checkpoint ... --out ...
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from envs.paths import setup_sys_path  # noqa: E402

setup_sys_path()
import pushcube_envs  # noqa: E402,F401  register PushCube-v0 in Gymnasium

GYM_ID = "PushCube-v0"
SEED_BASE = 900000
SUCCESS_RADIUS = 0.03


def _load_scenes(path, limit=0):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    scenes = payload["scenes"]
    if limit and limit > 0:
        scenes = scenes[:limit]
    return scenes, payload


def _record(scene, success, steps, dist, reward, fell):
    return {
        "scene_id": int(scene["scene_id"]),
        "cube_xy": scene["cube_xy"],
        "target_xy": scene["target_xy"],
        "success": bool(success),
        "steps": int(steps),
        "final_dist": round(float(dist), 6),
        "reward": round(float(reward), 4),
        "fell_off": bool(fell),
    }


def _summarize(records):
    n = len(records)
    succ = [r for r in records if r["success"]]
    return {
        "n_scenes": n,
        "success_count": len(succ),
        "success_rate": round(len(succ) / n, 4) if n else 0.0,
        "mean_steps": (
            round(float(np.mean([r["steps"] for r in records])), 2) if n else None
        ),
        "mean_success_steps": (
            round(float(np.mean([r["steps"] for r in succ])), 2) if succ else None
        ),
        "mean_final_dist": (
            round(float(np.mean([r["final_dist"] for r in records])), 4) if n else None
        ),
        "mean_reward": (
            round(float(np.mean([r["reward"] for r in records])), 4) if n else None
        ),
        "fell_off_count": int(np.sum([r["fell_off"] for r in records])),
    }


def run_act(scenes, ckpt, max_steps):
    import torch
    from pushcube_envs.push_cube_env import PushCubeEnv
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.envs import make_env_config
    import lerobot_push_cube_env  # noqa: F401  register push_cube EnvConfig

    pretrained = os.path.join(ckpt, "pretrained_model")
    if not os.path.isdir(pretrained):
        pretrained = ckpt
    cfg = ACTConfig.from_pretrained(pretrained)
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = make_policy(
        cfg=cfg, env_cfg=make_env_config("push_cube"), pretrained_path=pretrained
    )
    policy.eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=pretrained)
    device = next(policy.parameters()).device
    env = PushCubeEnv(obs_mode="both", max_episode_steps=max_steps, scene_override=True)
    records = []
    for scene in scenes:
        obs, info = env.reset(options={"scene": scene})
        torch.manual_seed(SEED_BASE + int(scene["scene_id"]))
        ep_reward = 0.0
        for t in range(max_steps):
            img = np.transpose(obs["image"], (2, 0, 1)).astype(np.float32) / 255.0
            canon = {
                "observation.images.main": torch.from_numpy(
                    np.ascontiguousarray(img)[None]
                ).to(device),
                "observation.state": torch.from_numpy(
                    np.ascontiguousarray(obs["state"]).astype(np.float32)[None]
                ).to(device),
            }
            with torch.inference_mode():
                processed = pre(canon)
                action = policy.select_action(processed)
                action = post(action)
            if isinstance(action, dict):
                action = action["action"]
            if isinstance(action, torch.Tensor):
                action = action.detach().cpu().numpy()
            raw = np.clip(
                np.asarray(action).reshape(-1)[:4],
                env.action_space.low,
                env.action_space.high,
            )
            obs, reward, term, trunc, info = env.step(raw)
            ep_reward += float(reward)
            if term or trunc:
                break
        cube = env.data.xpos[env._cube_body]
        dist = float(np.linalg.norm(cube[:2] - env.target_xy))
        rec = _record(
            scene,
            dist < SUCCESS_RADIUS,
            info.get("steps", t + 1),
            dist,
            ep_reward,
            info.get("fell_off", False),
        )
        records.append(rec)
        print(
            "[ACT] scene %02d success=%s steps=%d dist=%.4f"
            % (rec["scene_id"], rec["success"], rec["steps"], dist)
        )
    env.close()
    return records


def run_state_ppo(scenes, ckpt, max_steps):
    import gymnasium as gym
    from stable_baselines3 import PPO

    model = PPO.load(ckpt, device="cpu")
    env = gym.make(
        GYM_ID, obs_mode="state", scene_override=True, disable_env_checker=True
    )
    records = []
    for scene in scenes:
        obs, info = env.reset(options={"scene": scene})
        model.set_random_seed(SEED_BASE + int(scene["scene_id"]))
        ep_reward = 0.0
        for t in range(max_steps):
            action, _ = model.predict(obs, deterministic=False)
            obs, reward, term, trunc, info = env.step(action)
            ep_reward += float(reward)
            if term or trunc:
                break
        u = env.unwrapped
        cube = u.data.xpos[u._cube_body]
        dist = float(np.linalg.norm(cube[:2] - u.target_xy))
        rec = _record(
            scene,
            dist < SUCCESS_RADIUS,
            info.get("steps", t + 1),
            dist,
            ep_reward,
            info.get("fell_off", False),
        )
        records.append(rec)
        print(
            "[STATE_PPO] scene %02d success=%s steps=%d dist=%.4f"
            % (rec["scene_id"], rec["success"], rec["steps"], dist)
        )
    env.close()
    return records


def run_vision_ppo(scenes, ckpt, max_steps, device="cuda", frame_stack=4):
    """Reproduce VecFrameStack(n_stack) manually: SB3 2.9 VecFrameStack.reset
    does not accept ``options``, so the shared scene must be injected on the
    raw Gym env instead. Frame order matches SB3 (oldest first, newest last).
    """
    import gymnasium as gym
    from stable_baselines3 import PPO

    env = gym.make(
        GYM_ID,
        obs_mode="rgb",
        rgb_preset="train",
        scene_override=True,
        disable_env_checker=True,
    )
    model = PPO.load(ckpt, device=device)
    records = []
    for scene in scenes:
        obs, info = env.reset(options={"scene": scene})
        frames = np.repeat(obs, frame_stack, axis=0)
        model.set_random_seed(SEED_BASE + int(scene["scene_id"]))
        ep_reward = 0.0
        for t in range(max_steps):
            action, _ = model.predict(frames[None], deterministic=False)
            obs, reward, term, trunc, info = env.step(np.asarray(action).reshape(-1))
            ep_reward += float(reward)
            frames = np.concatenate([frames[1:], obs], axis=0)
            if term or trunc:
                break
        u = env.unwrapped
        cube = u.data.xpos[u._cube_body]
        dist = float(np.linalg.norm(cube[:2] - u.target_xy))
        rec = _record(
            scene,
            dist < SUCCESS_RADIUS,
            int(u._steps),
            dist,
            ep_reward,
            bool(u._cube_fell_off()),
        )
        records.append(rec)
        print(
            "[VISION_PPO] scene %02d success=%s steps=%d dist=%.4f"
            % (rec["scene_id"], rec["success"], rec["steps"], dist)
        )
    env.close()
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algo", required=True, choices=["act", "state_ppo", "vision_ppo"])
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument(
        "--limit", type=int, default=0, help="只跑前 N 个场景用于连通性自检，0 表示全部"
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--frame-stack", type=int, default=4)
    args = ap.parse_args()

    scenes, payload = _load_scenes(args.scenes, args.limit)
    print("=" * 68)
    print("[%s] scenes=%d checkpoint=%s" % (args.algo, len(scenes), args.checkpoint))
    if args.algo == "act":
        records = run_act(scenes, args.checkpoint, args.max_steps)
        observation = "both: 224x224 RGB + 13-d state"
        action_mode = "policy sampled action, fixed per-scene torch seed"
    elif args.algo == "state_ppo":
        records = run_state_ppo(scenes, args.checkpoint, args.max_steps)
        observation = "state: 13-d"
        action_mode = "stochastic action, fixed per-scene model seed"
    else:
        records = run_vision_ppo(
            scenes, args.checkpoint, args.max_steps, args.device, args.frame_stack
        )
        observation = "rgb: 84x84 gray, 4-frame stack"
        action_mode = "stochastic action, fixed per-scene model seed"

    out = {
        "algorithm": args.algo,
        "checkpoint": args.checkpoint,
        "observation": observation,
        "protocol": {
            "scene_file": str(args.scenes),
            "scene_master_seed": payload.get("master_seed"),
            "n_scenes": len(scenes),
            "max_steps": args.max_steps,
            "success_radius_m": SUCCESS_RADIUS,
            "action_mode": action_mode,
            "per_scene_seed_base": SEED_BASE,
            "randomization": payload.get("ranges"),
        },
        "summary": _summarize(records),
        "per_scene": records,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 68)
    print(
        "[%s] success_rate = %.3f (%d/%d)"
        % (
            args.algo,
            out["summary"]["success_rate"],
            out["summary"]["success_count"],
            len(scenes),
        )
    )
    print("[%s] raw data -> %s" % (args.algo, out_path))
    print("EVAL_GENERALIZATION_DONE")


if __name__ == "__main__":
    main()
