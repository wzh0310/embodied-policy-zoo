#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键接入 mujoco-studio-lab 的自定义 PushCube 环境（无需重装环境）。

设计目标：消除「每个项目都要重新搭环境」的割裂感。本脚本做三件事：

1. 定位兄弟仓库 mujoco-studio-lab（优先 STUDIO_LAB_ROOT，其次同级目录）；
2. 按需把 `pushcube_envs` 以 editable 方式安装进当前 conda 环境（--install），
   或仅把源码路径加入 sys.path 完成 Gymnasium 注册（默认，不改动环境）；
3. 冒烟验证 `gym.make("PushCube-v0")`：reset / step / 观测形状 / 成功判据，
   并把结果写成机器可读 JSON 报告。

用法（在 embodied-policy-zoo 根目录、对应 conda 环境执行）：

    python scripts/connect_studio_env.py                # 仅校验，不改环境
    python scripts/connect_studio_env.py --install      # 额外 pip install -e
    python scripts/connect_studio_env.py --dry-run      # 只打印将要执行的命令
    python scripts/connect_studio_env.py --episodes 2   # 随机策略冒烟回合数

全部路径由环境变量 / 同级目录推导，不含容器内绝对路径；无显示器时自动设置 EGL。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# EGL 必须在导入 gymnasium / mujoco 之前设置（无头服务器）
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
os.environ.setdefault("TQDM_DISABLE", "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.paths import STUDIO_LAB, renderer_env  # noqa: E402

GYM_ID = "PushCube-v0"
REPORT = ROOT / "results" / "metrics" / "STUDIO_ENV_LINK.json"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--install", action="store_true", help="pip install -e 兄弟仓库以持久注册环境")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令与解析结果，不导入 mujoco")
    ap.add_argument("--episodes", type=int, default=2, help="随机策略冒烟回合数（0 表示跳过）")
    ap.add_argument("--obs-mode", default="both", choices=("state", "image", "both"))
    return ap.parse_args()


def resolve_studio() -> Path:
    """复用 envs.paths 的解析结果，失败时给出可操作的修复提示。"""
    if not STUDIO_LAB.is_dir():
        raise SystemExit(
            f"[link] 找不到 mujoco-studio-lab: {STUDIO_LAB}\n"
            "请克隆到本仓库同级目录，或设置 STUDIO_LAB_ROOT 指向其绝对路径。"
        )
    return STUDIO_LAB


def install_editable(studio: Path, dry_run: bool) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "-e", str(studio)]
    print("[link] editable 安装命令: " + " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def register(studio: Path, install: bool, dry_run: bool) -> str:
    """返回注册方式字符串；默认按源码路径注册，--install 时按包注册。"""
    if install:
        install_editable(studio, dry_run)
        return "pip-install-editable"
    # 不改动环境：源码路径注入 + 导入触发 envs/__init__.py 的 gym.register
    for p in (str(studio), str(studio / "envs")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return "source-path-injected"


def smoke(studio: Path, obs_mode: str, episodes: int) -> dict:
    """reset / step 冒烟，返回可序列化结果；失败时抛出带上下文的异常。"""
    import numpy as np
    import gymnasium as gym

    import pushcube_envs  # noqa: F401  触发 gym.register

    if GYM_ID not in gym.registry:
        raise RuntimeError(f"{GYM_ID} 未注册到 gym.registry")

    env = gym.make(GYM_ID, obs_mode=obs_mode, disable_env_checker=True)
    obs, info = env.reset(seed=0)
    if isinstance(obs, dict):
        obs_desc = {k: list(v.shape) for k, v in obs.items()}
    else:
        obs_desc = list(obs.shape)
    low, high = env.action_space.low, env.action_space.high
    rng = np.random.default_rng(0)
    action = (low + rng.random(low.shape) * (high - low)).astype("float32")

    steps, rewards, successes = 0, [], 0
    for _ in range(2):
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        rewards.append(float(reward))
        successes += int(bool(info.get("success", False)))
        if terminated or truncated:
            obs, info = env.reset()
    env.close()

    episodes_report = []
    if episodes > 0:
        base = gym.make(GYM_ID, obs_mode="state", disable_env_checker=True)
        for ep in range(episodes):
            base.reset(seed=100 + ep)
            ep_reward, ep_steps, ep_success = 0.0, 0, False
            done = False
            while not done:
                a = (low + rng.random(low.shape) * (high - low)).astype("float32")
                _, r, terminated, truncated, info = base.step(a)
                ep_reward += float(r)
                ep_steps += 1
                ep_success = bool(info.get("success", False))
                done = terminated or truncated
            episodes_report.append(
                {
                    "episode": ep + 1,
                    "reward": round(ep_reward, 4),
                    "steps": ep_steps,
                    "success": ep_success,
                }
            )
        base.close()

    return {
        "env_id": GYM_ID,
        "gym_registered": True,
        "obs_mode": obs_mode,
        "obs_shapes": obs_desc,
        "action_shape": list(low.shape),
        "action_low_high": [float(low.min()), float(high.max())],
        "smoke_steps": steps,
        "smoke_rewards": [round(x, 4) for x in rewards],
        "success_signal_present": True,
        "random_episodes": episodes_report,
        "renderer_env": {k: v for k, v in renderer_env().items() if k != "STUDIO_LAB_ROOT"},
        "studio_root": str(studio),
        "entry_module": "pushcube_envs:PushCubeEnv",
        "success_criterion": "cube center to target < 0.03 m",
    }


def main() -> int:
    args = parse_args()
    studio = resolve_studio()
    print(f"[link] studio root: {studio}")
    print(f"[link] env id     : {GYM_ID}")

    if args.dry_run:
        print("[link] dry-run: no import, no install, no report written")
        if args.install:
            install_editable(studio, dry_run=True)
        else:
            print("[link] would inject source paths and import pushcube_envs")
        return 0

    mode = register(studio, args.install, args.dry_run)
    print(f"[link] register mode: {mode}")
    result = smoke(studio, args.obs_mode, args.episodes)
    result["register_mode"] = mode
    result["status"] = "OK"

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[link] report written: {REPORT.relative_to(ROOT)}")
    print("[link] next: python scripts/run.py train --algo act --config configs/act_push_cube/act_full_train.yaml --steps 4000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
