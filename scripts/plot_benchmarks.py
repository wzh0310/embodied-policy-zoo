#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一基准图表生成脚本。

从 outputs/benchmarks/ 三个套件的 results.json 与各算法训练过程数据，
生成四张统一风格的对比图（高清 PNG 存仓库 results/ 目录）：

  1. BENCH_PERFORMANCE_BARS.png        收敛后性能对比（成功率 + 平均奖励）
  2. BENCH_SAMPLE_EFFICIENCY_BARS.png  样本效率对比（10/30/100 条数据）
  3. BENCH_GENERALIZATION_LINES.png    泛化性对比（起点 ±1/±2/±3cm）
  4. BENCH_LEARNING_CURVES.png         学习曲线对比（成功率 vs 训练步数，对数轴）
  5. BENCHMARK_FIGURES_README.md       各图口径与数据来源说明

用法（lerobot 环境、仓库根目录执行）::

    python scripts/plot_benchmarks.py
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
BENCH = Path("/data/wzh/robot/outputs/benchmarks")
OUT = REPO / "results"
METRICS = REPO / "results" / "metrics"

# ---- 统一风格：跨图一致，容器无中文字体，标签用英文 ----
plt.rcParams.update(
    {
        "figure.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.framealpha": 0.9,
    }
)

COLORS = {
    "IQL-state": "tab:blue",
    "DT-state": "tab:orange",
    "DT-state-tuned": "tab:orange",
    "DT-vision": "tab:red",
    "ACT-vision": "tab:green",
    "BC-vision": "tab:purple",
    "PPO-state": "tab:brown",
    "PPO-vision": "tab:pink",
}


def _color(name):
    return COLORS.get(name, "tab:gray")


def load_suite(name):
    """读取套件结果 JSON，带存在性校验。"""
    path = BENCH / name / "results.json"
    if not path.exists():
        raise FileNotFoundError("缺少基准结果: %s（先运行 run_benchmarks.py）" % path)
    return json.loads(path.read_text(encoding="utf-8"))


def bar_panel(ax, labels, values, colors, title, ylabel, fmt="{:.0f}"):
    """柱状图面板：柱顶标数值，便于直接读数。"""
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    lo = min(0, min(values))
    ax.set_ylim(lo, max(values) * 1.25 + (0.5 if lo == 0 else 0.5))
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v,
            fmt.format(v),
            ha="center",
            va="bottom" if v >= 0 else "top",
            fontsize=9,
        )
    ax.tick_params(axis="x", rotation=15)


def plot_performance(rows):
    """图 1：收敛后平均成功率与平均奖励（±3cm、seed 0、100 回合）。"""
    rows = sorted(rows, key=lambda r: -r["success_rate"])
    names = [r["algorithm"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    bar_panel(
        ax1,
        names,
        [100 * r["success_rate"] for r in rows],
        [_color(n) for n in names],
        "Success rate after convergence (+-3cm, 100 eps)",
        "%",
    )
    bar_panel(
        ax2,
        names,
        [r["mean_reward"] for r in rows],
        [_color(n) for n in names],
        "Mean episode reward (+-3cm, 100 eps)",
        "reward",
        fmt="{:+.2f}",
    )
    fig.tight_layout()
    out = OUT / "BENCH_PERFORMANCE_BARS.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("[图1]", out)


def plot_sample_efficiency(rows):
    """图 2：离线算法在 10/30/100 条数据下的性能（20000 步、统一评估）。"""
    algos = sorted({r["algorithm"] for r in rows})
    sizes = sorted({r["data_episodes"] for r in rows})
    width = 0.8 / len(algos)
    import numpy as np

    x = np.arange(len(sizes))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, algo in enumerate(algos):
        sub = {r["data_episodes"]: r for r in rows if r["algorithm"] == algo}
        succ = [100 * sub[s]["success_rate"] if s in sub else 0 for s in sizes]
        rew = [sub[s]["mean_reward"] if s in sub else 0 for s in sizes]
        off = (i - (len(algos) - 1) / 2) * width
        kw = dict(
            width=width,
            color=_color(algo),
            edgecolor="black",
            linewidth=0.5,
            label=algo,
        )
        ax1.bar(x + off, succ, **kw)
        ax2.bar(x + off, rew, **kw)
        for xi, v in zip(x + off, succ):
            ax1.text(
                xi,
                v,
                "%.0f" % v,
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8,
            )
        for xi, v in zip(x + off, rew):
            ax2.text(
                xi,
                v,
                "%+.1f" % v,
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8,
            )
    for ax, title, ylab in (
        (ax1, "Success rate vs dataset size (20k grad steps)", "%"),
        (ax2, "Mean reward vs dataset size", "reward"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(["%d episodes" % s for s in sizes])
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.legend()
    fig.tight_layout()
    out = OUT / "BENCH_SAMPLE_EFFICIENCY_BARS.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("[图2]", out)


def plot_generalization(rows):
    """图 3：泛化性——成功率随起点随机范围（±1/±2/±3cm）的变化。"""
    algos = sorted({r["algorithm"] for r in rows})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for algo in algos:
        sub = sorted(
            (r for r in rows if r["algorithm"] == algo),
            key=lambda r: r["start_range_cm"],
        )
        xs = [r["start_range_cm"] for r in sub]
        succ = [100 * r["success_rate"] for r in sub]
        rew = [r["mean_reward"] for r in sub]
        kw = dict(marker="o", color=_color(algo), label=algo, linewidth=2)
        ax1.plot(xs, succ, **kw)
        ax2.plot(xs, rew, **kw)
    ax1.set_xlabel("cube start random range (cm)")
    ax1.set_ylabel("success rate (%)")
    ax1.set_title("Generalization: success vs start offset")
    ax1.set_xticks([1, 2, 3])
    ax2.set_xlabel("cube start random range (cm)")
    ax2.set_ylabel("mean episode reward")
    ax2.set_title("Generalization: reward vs start offset")
    ax2.set_xticks([1, 2, 3])
    ax1.legend()
    fig.tight_layout()
    out = OUT / "BENCH_GENERALIZATION_LINES.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("[图3]", out)


def _history_eval(path):
    """读取 IQL/DT 的 history.json，兼容顶层 eval 与 history.eval 两种结构。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ev = data.get("eval") or (data.get("history") or {}).get("eval") or []
    return [(e["step"], 100 * e.get("success_rate", 0)) for e in ev if "step" in e]


def _ppo_progress(path):
    """读取 SB3 progress.csv 中带 eval/success_rate 的行。"""
    pts = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            v = (row.get("eval/success_rate") or "").strip()
            if v:
                pts.append((int(row["time/total_timesteps"]), 100 * float(v)))
    return pts


def _ppo_eval_jsons(eval_dir):
    """读取 PPO-vision 各 checkpoint 的独立评估 JSON（evals/*.json）。"""
    import re

    pts = []
    for f in sorted(Path(eval_dir).glob("*.json")):
        m = re.search(r"(\d+)_steps", f.name)
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        sr = data.get("success_rate")
        if sr is None:
            continue
        step = int(m.group(1)) if m else data.get("timesteps", 2000000)
        pts.append((step, 100 * sr))
    return pts


def _act_curve(path):
    """读取 ACT 各 checkpoint 的 50 种子评估曲线。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    models = data.get("models", {}).get("act", {})
    return sorted(
        (int(k), 100 * v["success_rate"])
        for k, v in models.items()
        if "success_rate" in v
    )


def plot_learning_curves():
    """图 4：各算法训练过程中的评估成功率（x 为对数轴）。

    口径注意（已在图内注明）：模仿/离线算法 x 轴为训练步数，PPO 为环境交互步数；
    ACT 为 50 固定种子复评曲线；BC 训练期无评估记录，只有收敛后 26% 一点。
    """
    sources = [
        (
            "IQL-state",
            _history_eval("/data/wzh/robot/outputs/iql/expert_only/history.json"),
        ),
        (
            "DT-state",
            _history_eval(
                "/data/wzh/robot/outputs/dt/tune_state/mix20_norm/history.json"
            ),
        ),
        (
            "DT-vision",
            _history_eval("/data/wzh/robot/outputs/dt/dt_vision_gpu_v2/history.json"),
        ),
        ("ACT-vision", _act_curve(METRICS / "CHECKPOINT_CURVE.json")),
        (
            "PPO-state",
            _ppo_progress(BENCH / "ppo_state_full/ppo_state_s0/logs/progress.csv"),
        ),
        (
            "PPO-vision",
            _ppo_eval_jsons("/data/wzh/robot/outputs/ppo_vision/full_2m/evals"),
        ),
    ]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plotted = 0
    for name, pts in sources:
        if not pts:
            print("[跳过] %s 无过程曲线数据" % name)
            continue
        pts = sorted(pts)
        xs, ys = zip(*pts)
        ax.plot(
            xs,
            ys,
            marker="o",
            markersize=4,
            linewidth=1.8,
            color=_color(name),
            label=name,
            alpha=0.9,
        )
        plotted += 1
    if plotted == 0:
        raise RuntimeError("没有任何可用的学习曲线数据")
    ax.set_xscale("log")
    ax.set_xlabel("training progress (log scale; offline: grad steps, PPO: env steps)")
    ax.set_ylabel("eval success rate (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("Learning curves: eval success rate during training")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    out = OUT / "BENCH_LEARNING_CURVES.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("[图4]", out)


def write_readme():
    """图口径说明，防止后续引用时误读。"""
    text = """# 统一基准图表说明

全部图由 `scripts/plot_benchmarks.py` 生成，风格统一（matplotlib、tab10 配色、200dpi）。

| 图 | 文件 | 数据来源 | 口径 |
|---|---|---|---|
| 性能对比 | BENCH_PERFORMANCE_BARS.png | outputs/benchmarks/performance/results.json | ±3cm 随机起点、seed 0、100 回合 |
| 样本效率 | BENCH_SAMPLE_EFFICIENCY_BARS.png | outputs/benchmarks/sample_efficiency/results.json | 10/30/100 条 expert 数据、2 万步、统一评估 |
| 泛化性 | BENCH_GENERALIZATION_LINES.png | outputs/benchmarks/generalization/results.json | 起点 ±1/±2/±3cm、每档 50 回合 |
| 学习曲线 | BENCH_LEARNING_CURVES.png | 各算法训练 history.json / progress.csv / CHECKPOINT_CURVE.json | x 轴对数：离线算法为训练步数，PPO 为环境步数；ACT 为 50 种子复评 |

已知限制：BC 训练期无评估记录（日志只有存档事件），学习曲线图中只有收敛后单点
（BC-Vision 26%，见对比报告），故未画线；DT-state 的样本效率曲线受 target_return
标定影响，30 条档 50% 好于 100 条档 20%，引用时须连同口径说明。
"""
    out = OUT / "BENCHMARK_FIGURES_README.md"
    out.write_text(text, encoding="utf-8")
    print("[说明]", out)


def main():
    OUT.mkdir(exist_ok=True)
    plot_performance(load_suite("performance"))
    plot_sample_efficiency(load_suite("sample_efficiency"))
    plot_generalization(load_suite("generalization"))
    plot_learning_curves()
    write_readme()
    print("[完成] 4 张图 + 口径说明已写入", OUT)


if __name__ == "__main__":
    main()
