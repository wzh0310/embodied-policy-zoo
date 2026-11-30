# -*- coding: utf-8 -*-
"""IQL 离线训练主循环（一键启动）。

完全离线：训练步只从 OfflineReplayBuffer 采样 batch，依次更新 V/Q/策略三网，
零环境交互。每 eval-every 步在 MuJoCo 环境跑 10 回合记录成功率/奖励曲线，
每 save-every 步保存检查点。损失与评估曲线同时写 JSON 和 PNG。

用法（mujoco 环境）:
    python algos/iql/train_iql.py --obs-type state --max-steps 20000
    python algos/iql/train_iql.py --obs-type vision --max-steps 50000 \
        --batch-size 256 --device cuda
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from envs.paths import setup_sys_path, renderer_env, OUTPUTS  # noqa: E402

for _k, _v in renderer_env().items():
    os.environ.setdefault(_k, _v)
setup_sys_path()

import torch  # noqa: E402

from algos.iql.iql import IQLAgent  # noqa: E402
from algos.iql.replay_buffer import OfflineReplayBuffer  # noqa: E402
from algos.iql.eval_iql import evaluate_iql, make_eval_env  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-type", choices=["vision", "state"], default="vision")
    ap.add_argument("--qualities", nargs="+", default=["expert", "medium", "random"])
    ap.add_argument("--max-steps", type=int, default=20_000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--learning-rate", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument(
        "--encoder-lr-ratio",
        type=float,
        default=0.1,
        help="编码器学习率 / 策略头学习率，默认 1/10 防图像特征震荡",
    )
    ap.add_argument(
        "--adv-normalize",
        action="store_true",
        default=True,
        help="优势标准化（默认开启，稳定加权 BC）",
    )
    ap.add_argument(
        "--no-adv-normalize",
        dest="adv_normalize",
        action="store_false",
        help="关闭优势标准化",
    )
    ap.add_argument("--reward-scale", type=float, default=1.0)
    ap.add_argument(
        "--expectile-clip",
        type=float,
        default=20.0,
        help="exp(βA) 指数上限，须 < ~80 防 float32 溢出",
    )
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument(
        "--eval-randomize-start",
        action="store_true",
        help="评估时随机化立方体起点，避免固定起点成功率 0/100 二值化",
    )
    ap.add_argument("--eval-start-range", type=float, default=0.03)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument(
        "--data", default=None, help="离线数据 hdf5 路径（样本效率实验用数据子集）"
    )
    return ap.parse_args()


def plot_curves(history, out_dir):
    """损失与评估曲线 PNG（matplotlib 可选，失败不影响训练产物）。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    steps = history["step"]
    # 损失三合一
    fig, ax = plt.subplots(figsize=(8, 4))
    for key, label in [
        ("q_loss", "Q loss"),
        ("v_loss", "V loss"),
        ("policy_loss", "policy loss"),
    ]:
        vals = history.get(key, [])
        if vals:
            ax.plot(steps[: len(vals)], vals, label=label)
    ax.set_xlabel("update step")
    ax.set_ylabel("loss")
    ax.set_title("IQL offline training losses")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curves.png", dpi=120)
    plt.close(fig)
    # 评估成功率 / 奖励
    ev = history["eval"]
    if ev:
        xs = [e["step"] for e in ev]
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax1.plot(
            xs,
            [e["success_rate"] for e in ev],
            "o-",
            color="tab:blue",
            label="success rate",
        )
        ax1.set_xlabel("update step")
        ax1.set_ylabel("success rate", color="tab:blue")
        ax2 = ax1.twinx()
        ax2.plot(
            xs,
            [e["mean_episode_reward"] for e in ev],
            "s-",
            color="tab:red",
            label="mean reward",
        )
        ax2.set_ylabel("mean episode reward", color="tab:red")
        fig.tight_layout()
        fig.savefig(out_dir / "eval_curves.png", dpi=120)
        plt.close(fig)


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else (OUTPUTS / "iql" / ("iql_%s_s%d" % (args.obs_type, args.seed)))
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)

    buf = OfflineReplayBuffer(
        obs_type=args.obs_type,
        qualities=args.qualities,
        seed=args.seed,
        data_path=args.data,
    )
    agent = IQLAgent(
        obs_type=args.obs_type,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        tau=args.tau,
        beta=args.beta,
        encoder_lr_ratio=args.encoder_lr_ratio,
        adv_normalize=args.adv_normalize,
        reward_scale=args.reward_scale,
        expectile_clip=args.expectile_clip,
        device=device,
    )
    print("[data] %s" % json.dumps(buf.stats(), ensure_ascii=False))
    print(
        "[agent] obs=%s device=%s lr=%s(enc=%.1e) gamma=%s tau=%s beta=%s "
        "adv_norm=%s reward_scale=%s"
        % (
            args.obs_type,
            device,
            args.learning_rate,
            args.learning_rate * args.encoder_lr_ratio,
            args.gamma,
            args.tau,
            args.beta,
            args.adv_normalize,
            args.reward_scale,
        )
    )

    env = (
        make_eval_env(
            args.obs_type,
            randomize_start=args.eval_randomize_start,
            start_xy_range=args.eval_start_range,
        )
        if args.eval_every > 0
        else None
    )
    history = {"step": [], "q_loss": [], "v_loss": [], "policy_loss": [], "eval": []}
    t0 = time.time()
    for step in range(1, args.max_steps + 1):
        batch = buf.sample(args.batch_size)
        losses = agent.update(batch)
        if step % args.log_every == 0 or step == 1:
            history["step"].append(step)
            for k in ("q_loss", "v_loss", "policy_loss"):
                history[k].append(losses[k])
            print(
                "step %6d | Q %.4f V %.4f π %.4f | %.1fs"
                % (
                    step,
                    losses["q_loss"],
                    losses["v_loss"],
                    losses["policy_loss"],
                    time.time() - t0,
                ),
                flush=True,
            )
        if env is not None and step % args.eval_every == 0:
            m = evaluate_iql(agent, env, args.eval_episodes, seed=args.seed)
            history["eval"].append({"step": step, **m})
            print(
                "  ↳ eval@%d success %.0f%% reward %.4f"
                % (step, 100 * m["success_rate"], m["mean_episode_reward"]),
                flush=True,
            )
        if step % args.save_every == 0 or step == args.max_steps:
            ckpt = out_dir / "checkpoints" / ("iql_%d.pt" % step)
            agent.save(ckpt)
            agent.save(out_dir / "final_model.pt")
            print("  ↳ saved %s" % ckpt, flush=True)
    if env is not None:
        env.close()

    meta = {
        "args": vars(args),
        "device": device,
        "buffer": buf.stats(),
        "agent_config": agent.config,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "train_config.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_curves(history, out_dir)
    print("[done] %s (%.1fs)" % (out_dir, time.time() - t0))


if __name__ == "__main__":
    main()
