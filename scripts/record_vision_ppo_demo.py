# -*- coding: utf-8 -*-
"""录制视觉 PPO 完整任务演示视频（含成功案例与失败案例）。

真实策略逐帧推理（非开环回放）：加载最优视觉 PPO checkpoint，在 共享
泛化场景中选取确定的成功/失败场景，用 4 帧堆叠输入跑完整回合，同时用 MuJoCo
Renderer 渲染双视角：左=global_cam（第三人称全景），右=top_cam（策略观测视角）。
每帧叠加中文无法保证字体，故用英文标签 SUCCESS / FAILURE + 场景编号。

输出：
  results/videos/.clips/vision_ppo/*.mp4   单回合片段（中间产物）
  assets/videos/VISION_PPO_DEMO.mp4        合成成片
  assets/figures/vision_ppo_demo_preview.png 首帧预览
"""

import argparse
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from envs.paths import setup_sys_path  # noqa: E402

setup_sys_path()
import pushcube_envs  # noqa: E402,F401

CKPT = "/data/wzh/robot/outputs/ppo_vision/full_2m/checkpoints/vision_ppo_1800000_steps.zip"
SEED_BASE = 900000
SUCCESS_RADIUS = 0.03


def overlay(frame, title, subtitle):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    draw.rectangle([0, 0, w, 34], fill=(20, 20, 20))
    draw.text((10, 9), title, fill=(255, 255, 255))
    tw = draw.textlength(subtitle)
    draw.text((w - tw - 10, 9), subtitle, fill=(255, 220, 120))
    return np.asarray(img)


def build_stack(hist):
    while len(hist) < 4:
        hist.insert(0, hist[0])
    return np.concatenate(hist[-4:], axis=0)


def rollout(env, model, scene, max_steps, device):
    obs, info = env.reset(options={"scene": scene})
    hist = [obs]
    stack = build_stack(hist)
    model.set_random_seed(SEED_BASE + int(scene["scene_id"]))
    r_global = mujoco.Renderer(env.unwrapped.model, height=224, width=224)
    r_task = mujoco.Renderer(env.unwrapped.model, height=224, width=224)
    frames = []
    for t in range(max_steps):
        action, _ = model.predict(stack[None], deterministic=False)
        r_global.update_scene(env.unwrapped.data, camera="global_cam")
        r_task.update_scene(env.unwrapped.data, camera="top_cam")
        dual = np.concatenate([r_global.render(), r_task.render()], axis=1)
        frames.append(dual)
        obs, reward, term, trunc, info = env.step(np.asarray(action).reshape(-1))
        hist.append(obs)
        if len(hist) > 4:
            hist.pop(0)
        stack = build_stack(hist)
        if term or trunc:
            break
    r_global.close()
    r_task.close()
    u = env.unwrapped
    cube = u.data.xpos[u._cube_body]
    dist = float(np.linalg.norm(cube[:2] - u.target_xy))
    return frames, dist, dist < SUCCESS_RADIUS, int(u._steps)


def write_clip(frames, success, scene_id, out_path, fps=25):
    import cv2

    title = "VISION PPO - SUCCESS" if success else "VISION PPO - FAILURE"
    color_tag = "S" if success else "F"
    subt = "scene %d [%s]" % (scene_id, color_tag)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        tagged = overlay(fr, title, subt)
        vw.write(cv2.cvtColor(tagged, cv2.COLOR_RGB2BGR))
    vw.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", default="configs/generalization_scenes.json")
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--success-ids", type=int, nargs="+", default=[5, 7])
    ap.add_argument("--failure-ids", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import gymnasium as gym
    from stable_baselines3 import PPO

    payload = json.loads((REPO / args.scenes).read_text(encoding="utf-8"))
    scenes = payload["scenes"]
    by_id = {s["scene_id"]: s for s in scenes}
    env = gym.make(
        "PushCube-v0",
        obs_mode="rgb",
        rgb_preset="train",
        scene_override=True,
        disable_env_checker=True,
    )
    model = PPO.load(args.checkpoint, device=args.device)
    clips_dir = REPO / "results" / "videos" / ".clips" / "vision_ppo"

    manifest = []
    for scene_id, expect in [(i, True) for i in args.success_ids] + [
        (i, False) for i in args.failure_ids
    ]:
        scene = by_id[scene_id]
        frames, dist, success, steps = rollout(
            env, model, scene, args.max_steps, args.device
        )
        tag = "success" if success else "failure"
        out = clips_dir / ("%02d_%s_scene%02d.mp4" % (len(manifest), tag, scene_id))
        write_clip(frames, success, scene_id, out)
        manifest.append(
            {
                "clip": str(out.relative_to(REPO)),
                "scene_id": scene_id,
                "expected": "success" if expect else "failure",
                "actual": tag,
                "success": success,
                "dist": round(dist, 4),
                "steps": steps,
            }
        )
        print(
            "[DEMO] scene %02d expect=%s actual=%s steps=%d dist=%.4f -> %s"
            % (scene_id, expect, success, steps, dist, out.name),
            flush=True,
        )
    env.close()

    # 首帧预览
    prev = overlay(
        frames[0],
        "VISION PPO - %s" % ("SUCCESS" if success else "FAILURE"),
        "scene %d" % scene_id,
    )
    Image.fromarray(prev).save(
        REPO / "assets" / "figures" / "vision_ppo_demo_preview.png"
    )

    mf = clips_dir / "manifest.json"
    mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DEMO_CLIPS_DONE ->", clips_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
