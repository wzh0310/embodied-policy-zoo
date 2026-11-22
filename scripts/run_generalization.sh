#!/usr/bin/env bash
# 一键复现泛化性测试：生成统一场景 -> 三组算法评估 -> 汇总报告。
# 环境隔离：LeRobot 环境跑 ACT，mujoco 环境跑两组 PPO 与场景生成。
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

PY_MUJOCO=/opt/miniconda3/envs/mujoco/bin/python
PY_LEROBOT=/opt/miniconda3/envs/lerobot/bin/python

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBGL_ALWAYS_SOFTWARE=1
export EGL_PLATFORM=surfaceless
export TQDM_DISABLE=1

SCENES=configs/generalization_scenes.json
RAW=results/metrics/generalization

echo "[1/5] 生成统一场景集"
"$PY_MUJOCO" scripts/make_generalization_scenes.py

echo "[2/5] 评估 ACT（lerobot 环境）"
"$PY_LEROBOT" scripts/eval_generalization.py --algo act \
  --scenes "$SCENES" \
  --checkpoint /data/wzh/robot/outputs/act_chunk40/checkpoints/004000 \
  --out "$RAW/ACT_generalization_raw.json"

echo "[3/5] 评估状态 PPO（mujoco 环境）"
"$PY_MUJOCO" scripts/eval_generalization.py --algo state_ppo \
  --scenes "$SCENES" \
  --checkpoint /data/wzh/robot/outputs/ppo_tune_v2/ppo_guided_v2/final_model.zip \
  --out "$RAW/STATE_PPO_generalization_raw.json"

echo "[4/5] 评估视觉 PPO（mujoco 环境）"
"$PY_MUJOCO" scripts/eval_generalization.py --algo vision_ppo \
  --scenes "$SCENES" \
  --checkpoint /data/wzh/robot/outputs/ppo_vision/full_2m/checkpoints/vision_ppo_1800000_steps.zip \
  --out "$RAW/VISION_PPO_generalization_raw.json"

echo "[5/5] 汇总数据与报告"
"$PY_MUJOCO" scripts/summarize_generalization.py

echo "GENERALIZATION_ALL_DONE"
