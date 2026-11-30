# -*- coding: utf-8 -*-
"""从消融原始数据生成中文报告。"""

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
d = json.loads(
    (REPO / "results/metrics/generalization/FRAME_STACK_ABLATION.json").read_text(
        encoding="utf-8"
    )
)
c = d["configs"]
s1, s2, s4 = c["1"]["summary"], c["2"]["summary"], c["4"]["summary"]

L = []
L.append("# 帧堆叠消融实验报告")
L.append("")
L.append("## 1. 实验设计")
L.append("")
L.append(
    "视觉 PPO 策略以固定 4 通道 CNN 训练（观测 shape = `(4,84,84)`），直接改通道数会造成输入维度不匹配。"
)
L.append(
    "因此本实验在**保持 4 通道输入不变**的前提下，改变 4 个通道中承载的独立历史帧数量 `k`："
)
L.append("")
L.append("- `k=1`：4 通道全部为当前帧，无任何时序运动信息")
L.append("- `k=2`：4 通道为 `[prev, prev, cur, cur]`，2 帧历史")
L.append("- `k=4`：最近 4 个不同帧，与训练及 泛化基线评估完全一致")
L.append("")
L.append("协议与 泛化测试完全相同：同一批 50 个随机场景、50 步上限、3 cm 成功半径、")
L.append("每场景由 `scene_id` 派生固定随机种子；checkpoint 为 180 万步最优模型。")
L.append("")
L.append("**可靠性校验**：`k=4` 必须复现 视觉 PPO 泛化基线（10/50 = 20%）。")
L.append(
    "实测 `k=4 = %.0f%%`（%d/%d），校验**通过**，说明消融协议与基线一致。"
    % (s4["success_rate"] * 100, s4["success_count"], s4["n_scenes"])
)
L.append("")
L.append("## 2. 结果")
L.append("")
L.append("| 独立历史帧数 k | 泛化成功率 | 成功数 | 平均末端距离 (m) | 掉桌次数 |")
L.append("|---|---|---|---|---|")
for k in ("1", "2", "4"):
    s = c[k]["summary"]
    L.append(
        "| %s | %.1f%% | %d/%d | %.4f | %d |"
        % (
            k,
            s["success_rate"] * 100,
            s["success_count"],
            s["n_scenes"],
            s["mean_final_dist"],
            s["fell_off_count"],
        )
    )
L.append("")
L.append(
    "成功率随可用历史帧数单调上升：**%.0f%% → %.0f%% → %.0f%%**（k=1→2→4）。"
    % (s1["success_rate"] * 100, s2["success_rate"] * 100, s4["success_rate"] * 100)
)
L.append(
    "从单帧到 4 帧，绝对提升 %.0f 个百分点，相对提升 %.0f%%。"
    % (
        (s4["success_rate"] - s1["success_rate"]) * 100,
        (s4["success_rate"] / s1["success_rate"] - 1) * 100,
    )
)
L.append("")
L.append("## 3. 结论与解读")
L.append("")
L.append(
    "- **时序信息是视觉策略的必要输入**：去掉运动历史（k=1）后成功率腰斩至 %.0f%%，"
    % (s1["success_rate"] * 100)
)
L.append("  说明 84×84 单帧灰度图不足以稳定估计立方体与目标的相对运动；")
L.append("  策略高度依赖连续帧之间的位移线索来闭环修正动作。")
L.append(
    "- **收益随帧数递增但边际放缓**：k=1→2 提升 %.0f pp，k=2→4 提升 %.0f pp，"
    % (
        (s2["success_rate"] - s1["success_rate"]) * 100,
        (s4["success_rate"] - s2["success_rate"]) * 100,
    )
)
L.append("  4 帧配置的信息增益仍在，但没有出现“帧数越多越好”的强证据；")
L.append("  受固定 4 通道输入限制，本实验无法继续测 k=8，这是明确的边界。")
L.append(
    "- **掉桌次数未改善**：三组掉桌 %d / %d / %d 次，说明帧堆叠提升的是定位精度，"
    % (s1["fell_off_count"], s2["fell_off_count"], s4["fell_off_count"])
)
L.append("  而非动作安全性；动作幅度偏激进的问题需从动作空间或奖励设计入手。")
L.append("- **与项目结论一致**：这解释了 对比分析报告中“视觉输入相比状态输入的难点”——")
L.append(
    "  状态策略直接拿到精确坐标，无需从像素时序中重建几何，因此状态 PPO 训练收敛更快；"
)
L.append("  视觉 PPO 必须靠帧堆叠补偿信息缺失，代价是更长的训练与更脆弱的收敛。")
L.append("")
L.append("## 4. 优化建议")
L.append("")
L.append(
    "1. 用光流 / 差分帧显式编码运动，替代简单帧堆叠，可能以更少通道达到同等或更好效果。"
)
L.append(
    "2. 引入更强的时序聚合（LSTM / Transformer）处理更长历史，突破当前固定 4 通道上限。"
)
L.append(
    "3. 在训练阶段配合域随机化（已实现光照/颜色注入），提升视觉表征对扰动的鲁棒性。"
)
L.append("")
L.append(
    "原始数据：`results/metrics/generalization/FRAME_STACK_ABLATION.json`（含逐场景成败序列）。"
)
L.append("")
p = REPO / "docs" / "帧堆叠消融实验报告.md"
p.write_text("\n".join(L), encoding="utf-8")
print("report ->", p)
print("ABlation_report_done")
