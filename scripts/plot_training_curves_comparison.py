# -*- coding: utf-8 -*-
"""训练曲线对比图（奖励、成功率随训练量变化）。

数据源：
  - 视觉 PPO：outputs/ppo_vision/full_2m/logs/progress.csv（2M 步）
  - 状态 PPO：results/metrics/PPO_TUNED_PROGRESS.csv（rollout success）
  - ACT：results/metrics/CHECKPOINT_CURVE.json（checkpoint 成功率）
  - 视觉 PPO checkpoint 复核成功率：VISION_PPO_2M_SUMMARY.json

输出两张图（英文标签，容器 matplotlib 无中文字体）：
  assets/figures/TRAINING_CURVES_REWARD.png
  assets/figures/TRAINING_CURVES_SUCCESS.png
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "assets" / "figures"
M = REPO / "results" / "metrics"


def load_csv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                rows.append({k: float(v) for k, v in row.items() if v != ""})
            except ValueError:
                continue
    return rows


def moving_avg(vals, w):
    if len(vals) < w:
        return vals
    return [
        sum(vals[max(0, i - w + 1) : i + 1]) / min(i + 1, w) for i in range(len(vals))
    ]


def main():
    FIG.mkdir(parents=True, exist_ok=True)

    # ---- 视觉 PPO 2M 训练曲线 ----
    vis = load_csv(Path("/data/wzh/robot/outputs/ppo_vision/full_2m/logs/progress.csv"))
    vis_steps = [r.get("time/total_timesteps", 0) for r in vis]
    vis_succ = [r.get("rollout/success_rate", 0) * 100 for r in vis]
    vis_succ_ma = moving_avg(vis_succ, 50)

    vis2m = json.loads((M / "VISION_PPO_2M_SUMMARY.json").read_text(encoding="utf-8"))
    ck_evals = vis2m["checkpoint_evals_100ep"]
    ck_steps = [c["steps"] for c in ck_evals]
    ck_succ = [c["success_rate"] * 100 for c in ck_evals]
    ck_rew = [c["mean_episode_reward"] for c in ck_evals]

    # ---- 状态 PPO 曲线 ----
    tune = load_csv(M / "PPO_TUNED_PROGRESS.csv")
    st_steps = [r.get("time/total_timesteps", 0) for r in tune]
    st_succ = [r.get("rollout/success_rate", 0) * 100 for r in tune]
    st_succ_ma = moving_avg(st_succ, 5)
    base = load_csv(M / "PPO_BASELINE_PROGRESS.csv")
    bs_steps = [r.get("time/total_timesteps", 0) for r in base]
    bs_succ = [r.get("rollout/success_rate", 0) * 100 for r in base]

    # ---- ACT checkpoint 成功率 ----
    ckpt = json.loads((M / "CHECKPOINT_CURVE.json").read_text(encoding="utf-8"))
    act = ckpt["models"]["act"]
    act_steps = sorted(int(k) for k in act.keys())
    act_succ = [act[str(s)]["success_rate"] * 100 for s in act_steps]
    bc = ckpt["models"]["bc"]
    bc_succ = [bc[str(s)]["success_rate"] * 100 for s in act_steps]

    # ---- 图1：奖励 / 成功率随步数（视觉 PPO 主图 + 状态 PPO 对照）----
    fig, axes = plt.subplots(2, 1, figsize=(11, 10), sharex=False)

    ax = axes[0]
    ax.plot(
        vis_steps,
        vis_succ,
        color="#d62728",
        lw=0.8,
        alpha=0.35,
        label="Vision PPO rollout (raw)",
    )
    ax.plot(
        vis_steps,
        vis_succ_ma,
        color="#d62728",
        lw=2.2,
        label="Vision PPO rollout (MA50)",
    )
    ax.plot(
        ck_steps,
        ck_succ,
        "o-",
        color="#8c564b",
        lw=1.8,
        ms=5,
        label="Vision PPO checkpoint eval (100 ep)",
    )
    ax.axhline(70, ls="--", color="gray", lw=1.2, label="70% target (not reached)")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate vs training steps")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)

    ax = axes[1]
    ax.plot(
        ck_steps,
        ck_rew,
        "o-",
        color="#1f77b4",
        lw=2,
        ms=5,
        label="Vision PPO mean episode reward (checkpoint eval, 100 ep)",
    )
    ax.axhline(0, ls=":", color="gray", lw=1)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Mean episode reward")
    ax.set_title("Reward vs training steps (Vision PPO)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    p1 = FIG / "TRAINING_CURVES_REWARD.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    print("saved", p1)

    # ---- 图2：三组算法成功率对比（各自训练量维度）----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    ax = axes[0]
    ax.plot(act_steps, act_succ, "s-", color="#2ca02c", lw=2, ms=6, label="ACT")
    ax.plot(act_steps, bc_succ, "s--", color="#9467bd", lw=1.6, ms=5, label="BC")
    ax.axhline(70, ls="--", color="gray", lw=1)
    ax.set_xlabel("Gradient steps")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Imitation learning (fixed 50 seeds)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(
        bs_steps,
        bs_succ,
        color="#ff7f0e",
        lw=1.5,
        alpha=0.8,
        label="State PPO baseline",
    )
    ax.plot(st_steps, st_succ_ma, color="#d62728", lw=2, label="State PPO tuned (MA5)")
    ax.axhline(70, ls="--", color="gray", lw=1)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Rollout success rate (%)")
    ax.set_title("State PPO (rollout)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[2]
    ax.plot(vis_steps, vis_succ_ma, color="#d62728", lw=2, label="Vision PPO (MA50)")
    ax.plot(
        ck_steps, ck_succ, "o-", color="#8c564b", lw=1.6, ms=4, label="Checkpoint eval"
    )
    ax.axhline(70, ls="--", color="gray", lw=1)
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Vision PPO (2M steps)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    fig.suptitle("Training success-rate curves: IL vs RL, state vs vision", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = FIG / "TRAINING_CURVES_SUCCESS.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    print("saved", p2)
    print("PLOT_CURVES_DONE")


if __name__ == "__main__":
    main()
