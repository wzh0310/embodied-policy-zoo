# -*- coding: utf-8 -*-
"""IQL 单条轨迹可视化推理脚本。

加载检查点，在 MuJoCo PushCube 中跑一条完整轨迹，输出：
  1) 逐帧参数 JSON（步数/奖励/成功/末端到目标距离）
  2) MP4 双视角视频（global_cam 第三人称 + top_cam 主观测，与策略输入同视角）

用法（mujoco 环境）:
    python algos/iql/infer_iql.py --ckpt <final_model.pt> --seed 5 \
        --out assets/videos/iql_demo.mp4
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

from envs.paths import setup_sys_path, renderer_env  # noqa: E402

for _k, _v in renderer_env().items():
    os.environ.setdefault(_k, _v)
setup_sys_path()

import mujoco  # noqa: E402
import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
import pushcube_envs  # noqa: E402,F401

from algos.iql.eval_iql import (  # noqa: E402
    load_agent,
    make_eval_env,
    get_obs,
    denorm_action,
    GYM_ID,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", default=None, help="MP4 输出路径；不填则只打印轨迹")
    ap.add_argument("--no-video", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    agent = load_agent(args.ckpt)
    env = make_eval_env(agent.obs_type)
    unwrapped = env.unwrapped

    r_global = mujoco.Renderer(unwrapped.model, height=224, width=224)
    r_task = mujoco.Renderer(unwrapped.model, height=224, width=224)
    frames, trace = [], []
    obs, _ = env.reset(seed=args.seed)
    success = False
    for t in range(args.max_steps):
        if not args.no_video:
            r_global.update_scene(unwrapped.data, camera="global_cam")
            r_task.update_scene(unwrapped.data, camera="top_cam")
            frames.append(np.concatenate([r_global.render(), r_task.render()], axis=1))
        a = agent.act(get_obs(env, agent.obs_type), deterministic=True)
        obs, r, term, trunc, info = env.step(denorm_action(a))
        dist = float(unwrapped._cube_target_dist())
        success = bool(info.get("success", False)) or success
        trace.append(
            {
                "step": t + 1,
                "reward": round(float(r), 4),
                "cube_target_dist": round(dist, 4),
                "success": bool(info.get("success", False)),
            }
        )
        if term or trunc:
            break
    r_global.close()
    r_task.close()
    env.close()

    total_reward = round(sum(x["reward"] for x in trace), 4)
    print("=" * 60)
    print(
        "IQL 推理轨迹: %s | seed=%d | obs=%s"
        % (Path(args.ckpt).name, args.seed, agent.obs_type)
    )
    print("  步数       : %d" % len(trace))
    print("  累计奖励   : %.4f" % total_reward)
    print("  成功       : %s" % success)
    print("  末距离     : %.4f m" % (trace[-1]["cube_target_dist"] if trace else -1))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "ckpt": args.ckpt,
                    "seed": args.seed,
                    "obs_type": agent.obs_type,
                    "success": success,
                    "total_reward": total_reward,
                    "trace": trace,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print("  轨迹数据   : %s" % out)

    if frames and args.out:
        import cv2

        video_path = out.with_suffix(".mp4")
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(
            str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h)
        )
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        print("  视频       : %s" % video_path)


if __name__ == "__main__":
    main()
