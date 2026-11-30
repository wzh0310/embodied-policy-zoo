# -*- coding: utf-8 -*-
"""汇总 IQL 与 DT 各路线的训练曲线，生成统一对比图。

读取 /data/wzh/robot/outputs 下各实验的 history.json：
  - IQL: history.json 的 eval 列表（step/success_rate）
  - DT: history.json 的 history.eval 列表（step/success_rate）
输出两张图（英文标签，避免容器缺中文字体）：
  1) IQL vs DT 主路线成功率曲线
  2) DT 状态调优实验的过拟合对比
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/data/wzh/robot/outputs")
FIG = OUT / "compare_offline"
FIG.mkdir(parents=True, exist_ok=True)


def load(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def curve(path):
    """统一解析：兼容 IQL 顶层 eval 与 DT 嵌套 history.eval。"""
    d = load(path)
    if not d:
        return [], []
    pool = []
    if isinstance(d.get("eval"), list):
        pool.append(d["eval"])
    h = d.get("history")
    if isinstance(h, dict) and isinstance(h.get("eval"), list):
        pool.append(h["eval"])
    steps, succ = [], []
    for seq in pool:
        for x in seq:
            s = x.get("step")
            r = x.get("success_rate")
            if s is not None and r is not None:
                steps.append(s)
                succ.append(100 * float(r))
        if steps:
            break
    return steps, succ


# ---- 图1：IQL vs DT 主路线 ----
fig, ax = plt.subplots(figsize=(9, 5.5))
main = [
    ("IQL expert-only (state)", "#2ca02c", OUT / "iql/expert_only/history.json"),
    ("DT state baseline", "#1f77b4", OUT / "dt/dt_state_gpu_v2/history.json"),
    ("DT vision baseline", "#ff7f0e", OUT / "dt/dt_vision_gpu_v2/history.json"),
    (
        "DT vision pretrained+frozen",
        "#d62728",
        OUT / "dt/tune_vision/v_pre_frozen/history.json",
    ),
]
for name, color, path in main:
    s, r = curve(path)
    if s and r:
        ax.plot(s, r, marker="o", ms=3.5, lw=1.8, color=color, label=name)
ax.set_xlabel("Training steps")
ax.set_ylabel("Eval success rate (%)")
ax.set_title("IQL vs DT: training curves (in-training eval)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="best")
fig.tight_layout()
fig.savefig(FIG / "curve_iql_vs_dt.png", dpi=150)
plt.close(fig)

# ---- 图2：DT 状态调优过拟合对比 ----
fig, ax = plt.subplots(figsize=(9, 5.5))
experiments = [
    ("e20_norm (expert, K=20)", "e20_norm", "#1f77b4"),
    ("em20_norm (expert+medium)", "em20_norm", "#ff7f0e"),
    ("mix20_norm (mixed, K=20)", "mix20_norm", "#2ca02c"),
    ("e30_big (expert, K=30, d=256)", "e30_big", "#d62728"),
]
for label, exp, color in experiments:
    s, r = curve(OUT / ("dt/tune_state/%s/history.json" % exp))
    if s and r:
        ax.plot(s, r, marker="o", ms=3, lw=1.6, color=color, label=label)
ax.set_xlabel("Training steps")
ax.set_ylabel("Eval success rate (%)")
ax.set_title("DT state tuning: overfitting (in-training eval, target=8)")
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="best")
fig.tight_layout()
fig.savefig(FIG / "curve_dt_state_overfit.png", dpi=150)
plt.close(fig)

print("曲线图已保存:")
for p in ["curve_iql_vs_dt.png", "curve_dt_state_overfit.png"]:
    print(" ", FIG / p)
for name, _, path in main:
    s, r = curve(path)
    print(
        "  %-30s 点=%d 峰值=%.0f%% 末值=%.0f%%"
        % (name, len(r), max(r) if r else 0, r[-1] if r else 0)
    )
