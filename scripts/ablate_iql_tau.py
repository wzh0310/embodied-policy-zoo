#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IQL expectile 分位数系数 τ 消融实验。

固定 β=1.0、lr=1e-4、expert-only 数据、seed 0、1 万步训练，仅扫 τ 一维，
隔离「分位数系数对保守性与性能的影响」：

  - τ 越低（如 0.5）：V 贴近 Q 均值，优势信号弱，策略趋保守；
  - τ 越高（如 0.9）：V 逼近 Q 高分位，优势更锐利，但更易过拟合高优势样本。

每组训练完成后，用统一基准协议复评（±3cm 随机起点、seed 0、100 回合），
结果写 results/metrics/IQL_TAU_ABLATION.json 并打印汇总表。

用法（lerobot 环境、仓库根目录执行）::

    python scripts/ablate_iql_tau.py                        # 默认 0.5 0.7 0.8 0.9
    python scripts/ablate_iql_tau.py --taus 0.6 0.8         # 只跑指定组
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))  # 评估阶段要导入 common.registry

OUT_ROOT = Path("/data/wzh/robot/outputs/iql/ablate_tau")
RESULT = REPO / "results" / "metrics" / "IQL_TAU_ABLATION.json"


def train_one(tau, max_steps, device):
    """训练单个 τ 配置，返回输出目录。"""
    out_dir = OUT_ROOT / ("tau%.2f" % tau)
    if (out_dir / "final_model.pt").exists():
        print("[复用] %s 已有产物，跳过训练" % out_dir)
        return out_dir
    cmd = [
        sys.executable,
        "algos/iql/train_iql.py",
        "--obs-type",
        "state",
        "--qualities",
        "expert",
        "--max-steps",
        str(max_steps),
        "--batch-size",
        "256",
        "--learning-rate",
        "1e-4",
        "--tau",
        str(tau),
        "--beta",
        "1.0",
        "--encoder-lr-ratio",
        "0.1",
        "--adv-normalize",
        "--eval-every",
        "2000",
        "--eval-episodes",
        "30",
        "--eval-randomize-start",
        "--save-every",
        "2000",
        "--log-every",
        "1000",
        "--seed",
        "0",
        "--device",
        device,
        "--out-dir",
        str(out_dir),
    ]
    print("[训练] tau=%s -> %s" % (tau, out_dir))
    subprocess.run(cmd, check=True, cwd=REPO)
    return out_dir


def eval_one(tau, out_dir, episodes):
    """统一协议评估：±3cm 随机起点、seed 0。"""
    from common.registry import make_policy
    from common import eval_utils

    ck = out_dir / "final_model.pt"
    if not ck.exists():
        raise FileNotFoundError("缺少权重: %s" % ck)
    pol = make_policy("iql", str(ck))
    env = eval_utils.make_eval_env("state", randomize_start=True, start_xy_range=0.03)
    try:
        m = pol.eval(env, n_episodes=episodes, seed=0, max_steps=50)
    finally:
        env.close()
    row = {
        "tau": tau,
        "success_rate": m.success_rate,
        "mean_reward": m.mean_episode_reward,
        "mean_steps": m.mean_episode_steps,
        "episodes": episodes,
    }
    print(
        "[评估] tau=%s -> 成功率 %.0f%% (n=%d)" % (tau, 100 * m.success_rate, episodes)
    )
    return row


def train_best_succ(out_dir):
    """训练期最优评估成功率（辅助分析用，非最终口径）。"""
    hp = out_dir / "history.json"
    if not hp.exists():
        return None
    data = json.loads(hp.read_text(encoding="utf-8"))
    ev = data.get("eval") or (data.get("history") or {}).get("eval") or []
    return max((e.get("success_rate", 0) for e in ev), default=None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--taus", nargs="+", type=float, default=[0.5, 0.7, 0.8, 0.9])
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    for tau in args.taus:
        if not 0.5 <= tau < 1.0:
            raise ValueError("tau 必须在 [0.5, 1.0) 内，得到 %s" % tau)

    rows = []
    for tau in args.taus:
        out_dir = train_one(tau, args.max_steps, args.device)
        row = eval_one(tau, out_dir, args.episodes)
        row["train_best_success_rate"] = train_best_succ(out_dir)
        rows.append(row)

    RESULT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {
            "data": "expert-only",
            "beta": 1.0,
            "lr": 1e-4,
            "max_steps": args.max_steps,
            "seed": 0,
            "eval": "+-3cm random start, seed 0, %d episodes" % args.episodes,
        },
        "rows": rows,
    }
    RESULT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[完成] 结果写入", RESULT)
    print("\n| tau | 成功率 | 平均奖励 | 训练期最优 |")
    print("|---|---|---|---|")
    for r in rows:
        best = r.get("train_best_success_rate")
        print(
            "| %.2f | %.0f%% | %+.2f | %s |"
            % (
                r["tau"],
                100 * r["success_rate"],
                r["mean_reward"],
                "-" if best is None else "%.0f%%" % (100 * best),
            )
        )


if __name__ == "__main__":
    main()
