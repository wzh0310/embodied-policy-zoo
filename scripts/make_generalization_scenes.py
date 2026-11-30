# -*- coding: utf-8 -*-
"""生成统一泛化测试场景集（50 个，主种子固定，可复现）。

三类扰动：
  1) 立方体初始位置：以任务默认值为中心 ±3 cm
  2) 目标位置：以任务默认值为中心 ±5 cm
  3) 光照 / 桌面 / 物体颜色：轻微扰动（仅影响视觉输入）

产出的 JSON 由三组算法共同读取，保证在同一种子场景下横向对比。
"""

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CUBE_XY = np.array([0.62, -0.12])
TARGET_XY = np.array([0.82, -0.12])
LIGHT_RGB = np.array([0.85, 0.85, 0.82])
TABLE_RGBA = np.array([0.58, 0.40, 0.24, 1.0])
CUBE_RGBA = np.array([0.95, 0.42, 0.16, 1.0])
TARGET_RGBA = np.array([0.95, 0.12, 0.15, 0.35])


def make_scenes(n=50, master_seed=20261122):
    rng = np.random.default_rng(master_seed)
    scenes = []
    for i in range(n):
        for _ in range(200):
            cube = CUBE_XY + rng.uniform(-0.03, 0.03, size=2)
            target = TARGET_XY + rng.uniform(-0.05, 0.05, size=2)
            if np.linalg.norm(target - cube) >= 0.12:
                break
        light = np.clip(LIGHT_RGB + rng.uniform(-0.12, 0.12, size=3), 0.25, 1.0)
        table = TABLE_RGBA.copy()
        table[:3] = np.clip(table[:3] + rng.uniform(-0.08, 0.08, size=3), 0.05, 1.0)
        cube_rgba = CUBE_RGBA.copy()
        cube_rgba[:3] = np.clip(
            cube_rgba[:3] + rng.uniform(-0.05, 0.05, size=3), 0.05, 1.0
        )
        target_rgba = TARGET_RGBA.copy()
        target_rgba[:3] = np.clip(
            target_rgba[:3] + rng.uniform(-0.05, 0.05, size=3), 0.05, 1.0
        )
        scenes.append(
            {
                "scene_id": i,
                "cube_xy": [round(float(v), 6) for v in cube],
                "target_xy": [round(float(v), 6) for v in target],
                "light_rgb": [round(float(v), 6) for v in light],
                "table_rgba": [round(float(v), 6) for v in table],
                "cube_rgba": [round(float(v), 6) for v in cube_rgba],
                "target_rgba": [round(float(v), 6) for v in target_rgba],
            }
        )
    return scenes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    scenes = make_scenes(args.n, args.seed)
    payload = {
        "name": "push_cube_generalization_scenes",
        "master_seed": args.seed,
        "n_scenes": len(scenes),
        "ranges": {
            "cube_offset_m": 0.03,
            "target_offset_m": 0.05,
            "light_rgb_jitter": 0.12,
            "table_rgb_jitter": 0.08,
            "object_rgb_jitter": 0.05,
            "min_cube_target_distance_m": 0.12,
        },
        "scenes": scenes,
    }
    out = (
        Path(args.out) if args.out else REPO / "configs" / "generalization_scenes.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    d = np.array(
        [
            np.linalg.norm(np.array(s["target_xy"]) - np.array(s["cube_xy"]))
            for s in scenes
        ]
    )
    print("scenes ->", out, len(scenes))
    print(
        "cube-target distance: min %.3f mean %.3f max %.3f m"
        % (d.min(), d.mean(), d.max())
    )
    print("SCENES_DONE")


if __name__ == "__main__":
    main()
