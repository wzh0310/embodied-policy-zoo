# -*- coding: utf-8 -*-
"""帧堆叠消融：测量视觉 PPO 对时序信息的依赖程度。

约束：策略以固定 4 通道 CNN 训练（obs shape = (4,84,84)），直接改通道数会使
网络输入维度不匹配。因此本消融在**保持 4 通道输入不变**的前提下，改变 4 个
通道中承载的独立历史帧数量：

  k=1: 4 个通道全部填入当前帧        -> 无任何时序运动信息
  k=2: 4 个通道 = [prev,prev,cur,cur] -> 2 帧历史（保留 oldest-first 顺序）
  k=4: 4 个通道 = 最近 4 个不同帧     -> 与训练/基线评估完全一致

k=4 是 sanity check：必须复现 泛化测试 泛化基线（视觉 PPO 10/50 = 20%），
否则说明消融脚本与基线协议不一致，结果不可用。

评估协议与 eval_generalization.py 完全一致：同一 50 场景、50 步上限、3cm 半径、
每场景 scene_id 派生固定随机种子。输出逐场景 JSON + 汇总 Markdown。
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
import pushcube_envs  # noqa: E402,F401

GYM_ID = "PushCube-v0"
SEED_BASE = 900000
SUCCESS_RADIUS = 0.03
CKPT = "/data/wzh/robot/outputs/ppo_vision/full_2m/checkpoints/vision_ppo_1800000_steps.zip"


def build_stack(hist, k):
    """hist: list of last<=4 raw obs (1,84,84), oldest first. Return (4,84,84)."""
    cur = hist[-1]
    if k == 1:
        return np.repeat(cur, 4, axis=0)
    if k == 2:
        prev = hist[-2] if len(hist) >= 2 else cur
        return np.concatenate([prev, prev, cur, cur], axis=0)
    if k == 4:
        while len(hist) < 4:
            hist.insert(0, hist[0])
        return np.concatenate(hist[-4:], axis=0)
    raise ValueError(k)


def run(scenes, ckpt, k, max_steps, device):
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
        hist = [obs]
        stack = build_stack(hist, k)
        model.set_random_seed(SEED_BASE + int(scene["scene_id"]))
        ep_reward = 0.0
        for t in range(max_steps):
            action, _ = model.predict(stack[None], deterministic=False)
            obs, reward, term, trunc, info = env.step(np.asarray(action).reshape(-1))
            ep_reward += float(reward)
            hist.append(obs)
            if len(hist) > 4:
                hist.pop(0)
            stack = build_stack(hist, k)
            if term or trunc:
                break
        u = env.unwrapped
        cube = u.data.xpos[u._cube_body]
        dist = float(np.linalg.norm(cube[:2] - u.target_xy))
        records.append(
            {
                "scene_id": int(scene["scene_id"]),
                "success": bool(dist < SUCCESS_RADIUS),
                "steps": int(u._steps),
                "final_dist": round(dist, 6),
                "reward": round(ep_reward, 4),
                "fell_off": bool(u._cube_fell_off()),
            }
        )
        print(
            "[FRAME_STACK k=%d] scene %02d success=%s dist=%.4f"
            % (k, records[-1]["scene_id"], records[-1]["success"], dist),
            flush=True,
        )
    env.close()
    return records


def summarize(records):
    n = len(records)
    succ = [r for r in records if r["success"]]
    return {
        "n_scenes": n,
        "success_count": len(succ),
        "success_rate": round(len(succ) / n, 4) if n else 0.0,
        "mean_steps": round(float(np.mean([r["steps"] for r in records])), 2),
        "mean_final_dist": round(float(np.mean([r["final_dist"] for r in records])), 4),
        "fell_off_count": int(sum(r["fell_off"] for r in records)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", default="configs/generalization_scenes.json")
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument(
        "--out", default="results/metrics/generalization/FRAME_STACK_ABLATION.json"
    )
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4])
    args = ap.parse_args()

    payload = json.loads((REPO / args.scenes).read_text(encoding="utf-8"))
    scenes = payload["scenes"]
    out = {
        "experiment": "frame-stack ablation (test-time temporal context)",
        "checkpoint": args.checkpoint,
        "protocol": {
            "n_scenes": len(scenes),
            "max_steps": args.max_steps,
            "success_radius_m": SUCCESS_RADIUS,
            "scene_file": args.scenes,
            "note": "4-channel CNN fixed; k = number of distinct historical frames carried in the 4 channels.",
        },
        "configs": {},
    }
    for k in args.ks:
        print("=" * 60, "\nFRAME STACK k =", k, flush=True)
        recs = run(scenes, args.checkpoint, k, args.max_steps, args.device)
        s = summarize(recs)
        out["configs"][str(k)] = {
            "distinct_frames": k,
            "summary": s,
            "success_sequence": "".join("1" if r["success"] else "0" for r in recs),
            "per_scene": recs,
        }
        print(
            "[FRAME_STACK k=%d] success_rate=%.3f (%d/%d)"
            % (k, s["success_rate"], s["success_count"], len(scenes)),
            flush=True,
        )

    # sanity check: k=4 must match generalization baseline 20% (10/50)
    k4 = out["configs"].get("4")
    out["sanity_check"] = {
        "k4_reproduced_rate": k4["summary"]["success_rate"] if k4 else None,
        "generalization_baseline_rate": 0.20,
        "passed": bool(k4 and abs(k4["summary"]["success_rate"] - 0.20) < 0.041),
        "note": "k=4 配置应与 视觉 PPO 泛化基线一致（10/50±2），否则协议不一致。",
    }
    p = REPO / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ABLATION_DONE ->", p)
    print("SANITY_PASSED =", out["sanity_check"]["passed"])


if __name__ == "__main__":
    main()
