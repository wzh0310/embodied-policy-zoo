# -*- coding: utf-8 -*-
"""DT 目标回报（return-to-go）标定脚本。

DT 以目标回报为条件生成动作，目标回报过高/过低都会损害性能。
本脚本加载同一个检查点，在多个 target_return 下用统一随机起点标准评估，
输出每个目标值的成功率/奖励，便于选出最佳目标回报。

用法::

    python algos/dt/sweep_target.py --ckpt <ckpt.pt> \
        --targets 5 6 7 8 9 10 11 --episodes 30 --randomize-start \
        --out sweep.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from envs.paths import setup_sys_path, renderer_env  # noqa: E402

for _k, _v in renderer_env().items():
    os.environ.setdefault(_k, _v)
setup_sys_path()

import numpy as np  # noqa: E402

from algos.dt.eval_dt import load_agent, make_eval_env, evaluate_dt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument(
        "--targets", nargs="+", type=float, default=[3, 5, 6, 7, 8, 9, 10, 11, 12, 14]
    )
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--randomize-start", action="store_true")
    ap.add_argument("--start-xy-range", type=float, default=0.03)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model, ckpt = load_agent(args.ckpt, args.device)
    env = make_eval_env(model.obs_type, args.randomize_start, args.start_xy_range)
    results = []
    for tr in args.targets:
        m = evaluate_dt(model, env, args.episodes, tr, args.seed, args.max_steps)
        row = dict(m)
        row["target_return"] = tr
        results.append(row)
        print(
            "target %5.1f | 成功率 %3.0f%% (%d/%d) | 奖励 %.3f | 步数 %.1f"
            % (
                tr,
                100 * m["success_rate"],
                m["success_count"],
                args.episodes,
                m["mean_episode_reward"],
                m["mean_episode_steps"],
            ),
            flush=True,
        )
    env.close()

    best = max(results, key=lambda x: x["success_rate"])
    print("=" * 60)
    print(
        "最佳目标回报: %.1f -> 成功率 %.0f%% 奖励 %.3f"
        % (
            best["target_return"],
            100 * best["success_rate"],
            best["mean_episode_reward"],
        )
    )
    out = dict(
        ckpt=str(args.ckpt),
        step=ckpt.get("step"),
        episodes=args.episodes,
        randomize_start=args.randomize_start,
        results=results,
        best_target=best["target_return"],
    )
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print("结果已写入: %s" % p)


if __name__ == "__main__":
    main()
