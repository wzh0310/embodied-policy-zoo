# -*- coding: utf-8 -*-
"""离线算法统一对比评估。

对 IQL / DT 各路线的最优权重，用**完全相同**的评估标准复评：
  - 随机起点 randomize_start=True, start_xy_range=0.03（±3cm）
  - 相同 seed=0，相同回合数，相同 50 步上限，确定性策略
从而得到可横向比较的成功率/奖励/步数，并生成汇总 JSON + Markdown 表。

用法::

    python scripts/compare_offline.py --episodes 100 --out compare.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from envs.paths import setup_sys_path, renderer_env  # noqa: E402

for _k, _v in renderer_env().items():
    os.environ.setdefault(_k, _v)
setup_sys_path()

import numpy as np  # noqa: E402

from algos.iql.eval_iql import (
    load_agent as load_iql,
    evaluate_iql,
    make_eval_env as iql_env,
)  # noqa: E402
from algos.dt.eval_dt import (
    load_agent as load_dt,
    evaluate_dt,
    make_eval_env as dt_env,
)  # noqa: E402

OUT = Path("/data/wzh/robot/outputs")
# (名称, 算法, 权重路径, target_return, obs_type)
# target_return 均经 sweep_target.py 独立标定（见 compare_offline 报告）
CANDIDATES = [
    (
        "IQL-expert状态",
        "iql",
        OUT / "iql/expert_only/checkpoints/iql_10000.pt",
        None,
        "state",
    ),
    ("DT-状态baseline", "dt", OUT / "dt/dt_state_gpu_v2/final_model.pt", 8.0, "state"),
    (
        "DT-视觉baseline",
        "dt",
        OUT / "dt/dt_vision_gpu_v2/checkpoints/dt_2500.pt",
        7.0,
        "vision",
    ),
    (
        "DT-状态mix20调优",
        "dt",
        OUT / "dt/tune_state/mix20_norm/best_model.pt",
        8.0,
        "state",
    ),
    (
        "DT-视觉冻结微调",
        "dt",
        OUT / "dt/tune_vision/v_pre_frozen/best_model.pt",
        8.0,
        "vision",
    ),
]


def add_candidate_from_sweep():
    """保留接口兼容：默认不自动扩充，避免重复/未标定 target 的权重混入。"""
    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-xy-range", type=float, default=0.03)
    ap.add_argument(
        "--auto-tune-target",
        action="store_true",
        help="对未指定 target 的 DT 权重扫描目标回报选最优",
    )
    ap.add_argument("--out", default=str(OUT / "compare_offline/compare.json"))
    args = ap.parse_args()

    add_candidate_from_sweep()
    results = []
    for name, algo, ckpt, target, obs_hint in CANDIDATES:
        if not ckpt.exists():
            print("跳过（权重不存在）: %s -> %s" % (name, ckpt), flush=True)
            continue
        if algo == "iql":
            agent = load_iql(str(ckpt), device="cpu")
            env = iql_env(agent.obs_type, True, args.start_xy_range)
            m = evaluate_iql(agent, env, args.episodes, args.seed, deterministic=True)
            env.close()
            results.append(
                dict(
                    name=name,
                    algo=algo,
                    obs=agent.obs_type,
                    ckpt=str(ckpt),
                    target=None,
                    **m
                )
            )
        else:
            model, meta = load_dt(str(ckpt), device="cpu")
            env = dt_env(model.obs_type, True, args.start_xy_range)
            targets = [target] if target is not None else [8.0]
            if args.auto_tune_target:
                targets = [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
            best = None
            for tr in targets:
                m = evaluate_dt(model, env, args.episodes, tr, args.seed, 50)
                if best is None or m["success_rate"] > best[1]["success_rate"]:
                    best = (tr, m)
            env.close()
            results.append(
                dict(
                    name=name,
                    algo=algo,
                    obs=model.obs_type,
                    ckpt=str(ckpt),
                    target=best[0],
                    **best[1]
                )
            )
        r = results[-1]
        print(
            "%-24s | %-5s | target %4s | 成功 %3.0f%% (%d/%d) | 奖励 %+.3f"
            % (
                r["name"],
                r["algo"],
                r["target"],
                100 * r["success_rate"],
                r["success_count"],
                args.episodes,
                r["mean_episode_reward"],
            ),
            flush=True,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = dict(
        eval_standard=dict(
            episodes=args.episodes,
            seed=args.seed,
            randomize_start=True,
            start_xy_range=args.start_xy_range,
            max_steps=50,
            deterministic=True,
        ),
        results=results,
    )
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Markdown 表
    lines = [
        "| 算法/配置 | 观测 | 目标回报 | 成功率 | 平均奖励 | 平均步数 |",
        "|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda x: -x["success_rate"]):
        lines.append(
            "| %s | %s | %s | %.0f%% (%d/%d) | %+.3f | %.1f |"
            % (
                r["name"],
                r["obs"],
                r["target"] if r["target"] is not None else "-",
                100 * r["success_rate"],
                r["success_count"],
                args.episodes,
                r["mean_episode_reward"],
                r["mean_episode_steps"],
            )
        )
    md = "\n".join(lines) + "\n"
    (out.parent / "compare_table.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print("结果已写入: %s" % out)


if __name__ == "__main__":
    main()
