# -*- coding: utf-8 -*-
"""批量对比实验脚本：三组基准实验统一入口。

三组实验（详见 docs/统一基准对比报告.md）：
  performance      性能对比：各算法收敛权重，统一 100 回合 ±3cm 随机起点
  generalization   泛化性对比：起点偏移 ±1/2/3cm 三档，量化成功率下降
  sample_efficiency 样本效率：离线算法在 10/30/100 条数据子集上重训 + 评估

用法（mujoco 环境）::

    python scripts/run_benchmarks.py --suite performance --episodes 100
    python scripts/run_benchmarks.py --suite generalization --episodes 50
    python scripts/run_benchmarks.py --suite sample_efficiency --train-steps 20000

所有结果写 outputs/benchmarks/<suite>/（result JSON + markdown 汇总表），
统一口径：seed 0、确定性策略、get_unified_obs 观测、同一评估函数。
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
sys.path.insert(0, str(REPO))

OUT = Path("/data/wzh/robot/outputs/benchmarks")

# ---- 统一权重清单（收敛后最优，口径见方案文档）----
CANDIDATES = [
    (
        "iql",
        "IQL-state",
        "/data/wzh/robot/outputs/iql/expert_only/checkpoints/iql_10000.pt",
        {},
    ),
    (
        "dt",
        "DT-state-tuned",
        "/data/wzh/robot/outputs/dt/tune_state/mix20_norm/best_model.pt",
        {"target_return": 8.0},
    ),
    (
        "dt",
        "DT-vision",
        "/data/wzh/robot/outputs/dt/dt_vision_gpu_v2/checkpoints/dt_2500.pt",
        {"target_return": 7.0},
    ),
    (
        "act",
        "ACT-vision",
        "/data/wzh/robot/outputs/act_push_cube_final/checkpoints/004000",
        {},
    ),
    ("bc", "BC-vision", "/data/wzh/robot/outputs/bc_baseline/checkpoints/004000", {}),
    (
        "ppo",
        "PPO-state",
        "/data/wzh/robot/outputs/benchmarks/ppo_state_full/ppo_state_s0/final_model.zip",
        {"obs_type": "state"},
    ),
    (
        "ppo",
        "PPO-vision",
        "/data/wzh/robot/outputs/ppo_vision/full_2m/final_model.zip",
        {"obs_type": "vision"},
    ),
]


def load_policy(algo, ckpt, kw):
    from common.registry import make_policy

    return make_policy(algo, ckpt, **kw)


def eval_suite(names=None, episodes=100, ranges=(0.03,), tag=""):
    """统一评估：names 过滤候选；ranges 为起点偏移幅度列表。"""
    from common import eval_utils

    rows = []
    for algo, name, ckpt, kw in CANDIDATES:
        if names and not any(n.lower() in name.lower() for n in names):
            continue
        if not Path(ckpt).exists():
            print("[跳过] %s 权重不存在: %s" % (name, ckpt))
            continue
        pol = load_policy(algo, ckpt, kw)
        for rng in ranges:
            env = eval_utils.make_eval_env(
                pol.obs_type, randomize_start=True, start_xy_range=rng
            )
            t0 = time.time()
            m = pol.eval(env, n_episodes=episodes, seed=0, max_steps=50)
            env.close()
            row = {
                "algorithm": pol.algorithm,
                "name": name,
                "start_range_cm": rng * 100,
                "episodes": episodes,
                "success_rate": m.success_rate,
                "mean_reward": m.mean_episode_reward,
                "mean_steps": m.mean_episode_steps,
                "wall_s": round(time.time() - t0, 1),
            }
            rows.append(row)
            print(
                "[完成] %s ±%.0fcm -> %.0f%% (%.1fs)"
                % (name, rng * 100, 100 * m.success_rate, row["wall_s"])
            )
    return rows


def write_report(rows, suite, extra=None):
    """写结果 JSON + markdown 汇总表。

    ACT/BC 与其他算法分属 lerobot/mujoco 两个 conda 环境，同一 suite 需
    分两次运行；此处按 (name, start_range_cm) 去重合并已有结果，避免覆盖。
    """
    d = OUT / suite
    d.mkdir(parents=True, exist_ok=True)
    rj = d / "results.json"
    if rj.exists():
        try:
            old = json.loads(rj.read_text(encoding="utf-8"))
            keys = {
                (
                    r.get("name", r.get("algorithm")),
                    r.get("start_range_cm", r.get("data_episodes")),
                )
                for r in rows
            }
            rows = old + [
                r
                for r in rows
                if (
                    r.get("name", r.get("algorithm")),
                    r.get("start_range_cm", r.get("data_episodes")),
                )
                not in keys
            ]
        except (json.JSONDecodeError, KeyError):
            pass
    rows = sorted(
        rows,
        key=lambda r: (
            r.get("name", r.get("algorithm", "")),
            r.get("start_range_cm", r.get("data_episodes", 0)),
        ),
    )
    rj.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    has_range = all("start_range_cm" in r for r in rows)
    if has_range:
        lines = [
            "| 算法 | 起点± | 回合数 | 成功率 | 平均奖励 | 平均步数 |",
            "|---|---|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                "| %s | ±%.0fcm | %d | **%.0f%%** | %+.3f | %.1f |"
                % (
                    r["algorithm"],
                    r["start_range_cm"],
                    r["episodes"],
                    100 * r["success_rate"],
                    r["mean_reward"],
                    r["mean_steps"],
                )
            )
    else:  # 样本效率表（数据规模维度）
        lines = [
            "| 算法 | 数据条数 | 训练步数 | 成功率 | 平均奖励 |",
            "|---|---|---|---|---|",
        ]
        for r in rows:
            lines.append(
                "| %s | %d | %s | **%.0f%%** | %+.3f |"
                % (
                    r["algorithm"],
                    r["data_episodes"],
                    r.get("train_steps", "-"),
                    100 * r["success_rate"],
                    r["mean_reward"],
                )
            )
    if extra:
        lines += ["", extra]
    (d / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[报告] %s" % (d / "summary.md"))


def suite_performance(episodes, names=None):
    rows = eval_suite(names=names, episodes=episodes, ranges=(0.03,))
    write_report(rows, "performance")


def suite_generalization(episodes, names=None):
    rows = eval_suite(names=names, episodes=episodes, ranges=(0.01, 0.02, 0.03))
    write_report(
        rows,
        "generalization",
        extra="泛化性量化：±3cm 相对 ±1cm 的成功率下降幅度见 results.json。",
    )


def suite_sample_efficiency(train_steps, episodes):
    """离线算法（IQL/DT）在 10/30/100 条子集上重训 + 统一评估。

    训练用 GPU；每档数据规模独立输出目录，产物含 history.json 可复现曲线。
    """
    rows = []
    data_dir = REPO / "data" / "subsets"
    for n in (10, 30, 100):
        sub = data_dir / ("sub%d.hdf5" % n)
        if not sub.exists():
            subprocess.run(
                [sys.executable, "data/make_subset.py", "--sizes", str(n)], check=True
            )
        for algo, extra in (
            ("iql", ["--obs-type", "state", "--qualities", "expert"]),
            ("dt", ["--obs-type", "state", "--target-return", "8"]),
        ):
            name = "%s-sub%d" % (algo.upper(), n)
            out_dir = OUT / "sample_efficiency" / ("%s_%d" % (algo, n))
            cmd = (
                [
                    sys.executable,
                    (
                        "algos/iql/train_iql.py"
                        if algo == "iql"
                        else "algos/dt/train_dt.py"
                    ),
                ]
                + extra
                + [
                    "--max-steps",
                    str(train_steps),
                    "--data",
                    str(sub),
                    "--device",
                    "cuda",
                    "--out-dir",
                    str(out_dir),
                    "--eval-every",
                    "999999",
                    "--save-every",
                    "999999",
                    "--log-every",
                    "500",
                    "--seed",
                    "0",
                ]
            )
            print("[训练] %s (%d 条, %d 步)" % (name, n, train_steps))
            subprocess.run(cmd, check=True)
            # 加载产物并统一评估
            from common.registry import make_policy

            if algo == "iql":
                ck = out_dir / "final_model.pt"
            else:
                ck = out_dir / "final_model.pt"
            pol = make_policy(
                algo, str(ck), **({"target_return": 8.0} if algo == "dt" else {})
            )
            from common import eval_utils

            env = eval_utils.make_eval_env(
                "state", randomize_start=True, start_xy_range=0.03
            )
            m = pol.eval(env, n_episodes=episodes, seed=0, max_steps=50)
            env.close()
            rows.append(
                {
                    "algorithm": pol.algorithm,
                    "data_episodes": n,
                    "train_steps": train_steps,
                    "success_rate": m.success_rate,
                    "mean_reward": m.mean_episode_reward,
                }
            )
            print("[完成] %s -> %.0f%%" % (name, 100 * m.success_rate))
    write_report(rows, "sample_efficiency")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--suite",
        required=True,
        choices=["performance", "generalization", "sample_efficiency", "all"],
    )
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument(
        "--train-steps",
        type=int,
        default=20000,
        help="sample_efficiency 的每档训练步数",
    )
    ap.add_argument(
        "--only", nargs="*", default=None, help="只跑名单内算法（子串匹配，如 iql act）"
    )
    args = ap.parse_args()

    if args.suite in ("performance", "all"):
        suite_performance(args.episodes, args.only)
    if args.suite in ("generalization", "all"):
        suite_generalization(args.episodes, args.only)
    if args.suite in ("sample_efficiency", "all"):
        suite_sample_efficiency(args.train_steps, max(args.episodes, 30))


if __name__ == "__main__":
    main()
