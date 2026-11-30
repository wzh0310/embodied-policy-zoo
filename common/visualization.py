# -*- coding: utf-8 -*-
"""统一可视化工具：从各算法零散的 plot 脚本抽离的公共绘图函数。

所有图使用英文标签（容器缺中文字体），输入为 TrainingLogger 产出的
history.json，或任意包含 eval 记录的 dict，保证跨算法画法一致。
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_history(path) -> Dict[str, Any]:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


def _extract_eval(history: Dict[str, Any]):
    h = history.get("history", history)
    seq = h.get("eval", [])
    steps = [x["step"] for x in seq if "step" in x]
    succ = [100 * x.get("success_rate", 0) for x in seq if "step" in x]
    rew = [x.get("mean_episode_reward", 0) for x in seq if "step" in x]
    return steps, succ, rew


def plot_success_curves(
    experiments: List[tuple], out_path, title="Success rate by algorithm", ylim=(0, 100)
):
    """多算法成功率对比图。

    experiments: [(label, history_path_or_dict), ...]
    """
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.cm.tab10.colors
    for i, (label, src) in enumerate(experiments):
        hist = load_history(src) if isinstance(src, (str, Path)) else src
        s, r, _ = _extract_eval(hist)
        if s:
            ax.plot(
                s,
                r,
                marker="o",
                ms=3,
                lw=1.8,
                color=colors[i % len(colors)],
                label=label,
            )
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Success rate (%)")
    ax.set_title(title)
    ax.set_ylim(*ylim)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_reward_curves(
    experiments: List[tuple], out_path, title="Episode reward by algorithm"
):
    """多算法平均奖励对比图。"""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.cm.tab10.colors
    for i, (label, src) in enumerate(experiments):
        hist = load_history(src) if isinstance(src, (str, Path)) else src
        s, _, rew = _extract_eval(hist)
        if s:
            ax.plot(
                s,
                rew,
                marker="o",
                ms=3,
                lw=1.8,
                color=colors[i % len(colors)],
                label=label,
            )
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Mean episode reward")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
