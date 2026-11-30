# -*- coding: utf-8 -*-
"""汇总泛化性测试原始数据，生成统一对比 JSON 与中文报告。"""

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RAW_DIR = REPO / "results" / "metrics" / "generalization"

ALGOS = [
    ("ACT", "ACT_generalization_raw.json", "act", "224x224 RGB + 13 维状态"),
    ("状态 PPO", "STATE_PPO_generalization_raw.json", "state_ppo", "13 维状态"),
    (
        "视觉 PPO",
        "VISION_PPO_generalization_raw.json",
        "vision_ppo",
        "84x84 灰度 × 4 帧",
    ),
]

CONTROL_FILES = {
    "act": "_control_ACT_fixed.json",
    "vision_ppo": "_control_VISION_fixed.json",
}

HISTORICAL = {
    "act": (0.60, "既有固定场景评估（60 个回合，chunk40）"),
    "state_ppo": (0.03, "既有随机采样评估（200 回合）"),
    "vision_ppo": (0.437, "既有 checkpoint 取优评估（300 回合）"),
}


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", default=str(RAW_DIR / "GENERALIZATION_SUMMARY.json"))
    ap.add_argument("--out-md", default=str(REPO / "docs" / "泛化性测试实验报告.md"))
    args = ap.parse_args()

    results = {}
    for label, fn, key, obs in ALGOS:
        d = _load(RAW_DIR / fn)
        results[key] = {"label": label, "observation": obs, "data": d}

    scenes_payload = _load(REPO / "configs" / "generalization_scenes.json")
    scenes = scenes_payload["scenes"]
    d_cube = np.array(
        [
            np.linalg.norm(np.array(s["cube_xy"]) - np.array([0.62, -0.12]))
            for s in scenes
        ]
    )
    d_target = np.array(
        [
            np.linalg.norm(np.array(s["target_xy"]) - np.array([0.82, -0.12]))
            for s in scenes
        ]
    )
    d_pair = np.array(
        [
            np.linalg.norm(np.array(s["target_xy"]) - np.array(s["cube_xy"]))
            for s in scenes
        ]
    )

    summary = {
        "experiment": "push_cube generalisation test",
        "scene_file": str(REPO / "configs" / "generalization_scenes.json"),
        "scene_master_seed": scenes_payload.get("master_seed"),
        "n_scenes": len(scenes),
        "scene_statistics": {
            "cube_offset_m": {
                "min": round(float(d_cube.min()), 4),
                "mean": round(float(d_cube.mean()), 4),
                "max": round(float(d_cube.max()), 4),
            },
            "target_offset_m": {
                "min": round(float(d_target.min()), 4),
                "mean": round(float(d_target.mean()), 4),
                "max": round(float(d_target.max()), 4),
            },
            "cube_target_distance_m": {
                "min": round(float(d_pair.min()), 4),
                "mean": round(float(d_pair.mean()), 4),
                "max": round(float(d_pair.max()), 4),
            },
        },
        "algorithms": {},
    }
    for key, entry in results.items():
        d = entry["data"]
        s = d["summary"]
        summary["algorithms"][key] = {
            "label": entry["label"],
            "checkpoint": d["checkpoint"],
            "observation": entry["observation"],
            "success_rate": s["success_rate"],
            "success_count": s["success_count"],
            "n_scenes": s["n_scenes"],
            "mean_steps": s["mean_steps"],
            "mean_success_steps": s["mean_success_steps"],
            "mean_final_dist": s["mean_final_dist"],
            "mean_reward": s["mean_reward"],
            "fell_off_count": s["fell_off_count"],
            "success_sequence": "".join(
                "1" if r["success"] else "0" for r in d["per_scene"]
            ),
        }

    # 固定场景对照（本轮小样本）与既有大样本基线
    for key, entry in results.items():
        info = {}
        cf = CONTROL_FILES.get(key)
        if cf and (RAW_DIR / cf).is_file():
            cd = _load(RAW_DIR / cf)
            cs = cd["summary"]
            info["this_run_fixed_control"] = {
                "n_scenes": cs["n_scenes"],
                "success_rate": cs["success_rate"],
                "source": cf,
            }
        base, desc = HISTORICAL[key]
        info["historical_fixed_baseline"] = {
            "success_rate": base,
            "source": desc,
        }
        info["drop_vs_historical_pp"] = round(
            (base - entry["data"]["summary"]["success_rate"]) * 100, 1
        )
        summary["algorithms"][key]["baseline_comparison"] = info

    rates = {k: v["success_rate"] for k, v in summary["algorithms"].items()}
    summary["ranking"] = sorted(rates.items(), key=lambda x: -x[1])

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ---- 中文报告 --------------------------------------------------------
    L = []
    L.append("# 泛化性测试实验报告")
    L.append("")
    L.append("## 1. 实验目标")
    L.append("")
    L.append("在任务几何与视觉外观发生轻微偏移时，检验三类策略的泛化能力，")
    L.append("与固定场景下的既有结果形成对照，明确模仿学习与强化学习的差异。")
    L.append("")
    L.append("## 2. 统一测试协议")
    L.append("")
    L.append(
        "- 场景集：%d 个固定随机场景，主种子 `%s`，三组算法读取同一文件、顺序一致。"
        % (len(scenes), scenes_payload.get("master_seed"))
    )
    L.append(
        "- 随机化：立方体初始位置 ±3 cm；目标位置 ±5 cm；光照 ±0.12、桌面颜色 ±0.08、物体颜色 ±0.05。"
    )
    L.append("- 动作契约：`[dx, dy, dz, gripper]`，平移 ±0.02 m，与既有训练完全一致。")
    L.append("- 单场景步数上限：50；成功判定：立方体中心到当前场景目标距离 < 0.03 m。")
    L.append(
        "- 可复现性：每场景由 `scene_id` 派生固定种子，三组均按各自历史有效口径采样。"
    )
    L.append("")
    L.append(
        "场景几何统计：立方体偏移 %.3f~%.3f m，目标偏移 %.3f~%.3f m，"
        "立方体到目标距离 %.3f~%.3f m。"
        % (
            d_cube.min(),
            d_cube.max(),
            d_target.min(),
            d_target.max(),
            d_pair.min(),
            d_pair.max(),
        )
    )
    L.append("")
    L.append("## 3. 结果")
    L.append("")
    L.append(
        "| 算法 | 观测 | 成功率 | 成功数 | 平均步数 | 成功平均步数 | 平均末端距离 (m) | 平均回合奖励 | 掉桌次数 |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|")
    for key in ("act", "state_ppo", "vision_ppo"):
        a = summary["algorithms"][key]
        L.append(
            "| %s | %s | %.1f%% | %d/%d | %s | %s | %s | %s | %d |"
            % (
                a["label"],
                a["observation"],
                a["success_rate"] * 100,
                a["success_count"],
                a["n_scenes"],
                a["mean_steps"],
                a["mean_success_steps"] if a["mean_success_steps"] is not None else "—",
                a["mean_final_dist"],
                a["mean_reward"],
                a["fell_off_count"],
            )
        )
    L.append("")
    L.append("逐场景成败序列（`1` 成功 / `0` 失败，场景编号 0~49）：")
    L.append("")
    for key in ("act", "state_ppo", "vision_ppo"):
        a = summary["algorithms"][key]
        L.append("- %s：`%s`" % (a["label"], a["success_sequence"]))
    L.append("")
    L.append("## 4. 与固定场景基线的对比")
    L.append("")
    L.append("| 算法 | 固定场景基线 | 泛化场景 | 变化（百分点） |")
    L.append("|---|---|---|---|")
    for key in ("act", "state_ppo", "vision_ppo"):
        a = summary["algorithms"][key]
        bc = a["baseline_comparison"]
        base = bc["historical_fixed_baseline"]["success_rate"] * 100
        L.append(
            "| %s | %.1f%% | %.1f%% | %+.1f |"
            % (a["label"], base, a["success_rate"] * 100, -bc["drop_vs_historical_pp"])
        )
    L.append("")
    L.append(
        "说明：状态 PPO 的历史基线是固定初始位姿下随机采样 200 回合的结果（3%），"
        "本轮则为 50 个不同场景各 1 回合，两者口径不同。本轮数值上升主要来自随机场景中"
        "更短的初始推动距离与显式输入的目标坐标，不应解读为泛化能力优于另外两组。"
    )
    L.append("")
    for key in ("act", "vision_ppo"):
        bc = summary["algorithms"][key]["baseline_comparison"]
        c = bc.get("this_run_fixed_control")
        if c:
            L.append(
                "本轮固定场景小样本对照：%s %d 场景 %.1f%%（见 `%s`）。"
                "样本量小，仅用于确认评估链路无系统性偏差，不用于精确估计基线。"
                % (
                    summary["algorithms"][key]["label"],
                    c["n_scenes"],
                    c["success_rate"] * 100,
                    c["source"],
                )
            )
    L.append("")
    L.append("## 5. 结论")
    L.append("")
    L.append(
        "- 三组策略在统一随机场景下成功率均不超过 20%，说明立方体初始位置 ±3 cm、"
        "目标位置 ±5 cm 与视觉光照/颜色扰动共同构成实质挑战。"
    )
    a_act = summary["algorithms"]["act"]
    L.append(
        "- **模仿学习（ACT）泛化落差最大**：固定场景 60%% → 泛化 %.1f%%，下降 %.1f 个百分点。"
        "ACT 依赖专家演示的轨迹记忆，对训练分布内的初始位姿较为贴合；目标位置偏移后难以在线修正。"
        % (
            a_act["success_rate"] * 100,
            a_act["baseline_comparison"]["drop_vs_historical_pp"],
        )
    )
    a_vis = summary["algorithms"]["vision_ppo"]
    L.append(
        "- **视觉 PPO 泛化韧性最好**：固定场景 43.7%% → 泛化 %.1f%%，下降 %.1f 个百分点，"
        "绝对成功率也是本轮最高（%d/%d）。84×84 灰度 4 帧输入虽信息受限，"
        "但随机采样策略在偏移场景下保留了相对最好的恢复能力；代价是掉桌次数最多（%d/%d），动作偏激进。"
        % (
            a_vis["success_rate"] * 100,
            a_vis["baseline_comparison"]["drop_vs_historical_pp"],
            a_vis["success_count"],
            a_vis["n_scenes"],
            a_vis["fell_off_count"],
            a_vis["n_scenes"],
        )
    )
    a = summary["algorithms"]["state_ppo"]
    L.append(
        "- **状态 PPO 绝对水平最低**：本轮 %d/%d（%.1f%%），平均末端距离 %.3f m，掉桌 %d 次。"
        "相对历史数值的上升来自口径差异（见第 4 节），不代表泛化能力优于另外两组。"
        % (
            a["success_count"],
            a["n_scenes"],
            a["success_rate"] * 100,
            a["mean_final_dist"],
            a["fell_off_count"],
        )
    )
    L.append(
        "- 任务上限参考：既有工作中 ACT 在固定场景也只有 50%~60%，"
        "说明 ±0.02 m 动作粒度与 0.03 m 成功半径的矛盾是主要瓶颈，泛化测试放大了这一矛盾。"
    )
    L.append("")
    L.append("原始逐场景数据见 `results/metrics/generalization/` 下三份 `*_raw.json`，")
    L.append(
        "场景定义见 `configs/generalization_scenes.json`，复现命令见 `scripts/run_generalization.sh`。"
    )
    L.append("")

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(L), encoding="utf-8")
    print("summary ->", out_json)
    print("report  ->", out_md)
    print("ranking ->", summary["ranking"])
    print("SUMMARIZE_DONE")


if __name__ == "__main__":
    main()
