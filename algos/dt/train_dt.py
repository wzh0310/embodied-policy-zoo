# -*- coding: utf-8 -*-
"""Decision Transformer 离线训练主循环（一键启动）。

完全离线：每步从 DTSequenceDataset 随机采样长度 K 的序列片段，把三元组
(R,s,a) token 化后送因果 Transformer，只在动作位置算 MSE 并反传。
每 eval-every 步在 MuJoCo 环境以目标回报为条件跑若干回合记录成功率曲线，
每 save-every 步存检查点；损失/评估曲线同时写 JSON 与 PNG。

用法（mujoco 环境）::

    python algos/dt/train_dt.py --config algos/dt/dt_push_cube.yaml
    python algos/dt/train_dt.py --obs-type vision --max-steps 20000 \
        --device cuda --eval-episodes 10
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from envs.paths import setup_sys_path, renderer_env, OUTPUTS  # noqa: E402

for _k, _v in renderer_env().items():
    os.environ.setdefault(_k, _v)
setup_sys_path()

import torch  # noqa: E402

from algos.dt.decision_transformer import DecisionTransformer  # noqa: E402
from algos.dt.sequence_dataset import DTSequenceDataset  # noqa: E402
from algos.dt.eval_dt import evaluate_dt, make_eval_env  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(Path(__file__).with_name("dt_push_cube.yaml"))
    )
    # 以下均可在命令行覆盖 YAML 配置
    ap.add_argument("--obs-type", choices=["state", "vision"], default=None)
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--n-heads", type=int, default=None)
    ap.add_argument("--dim-feedforward", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--encoder-lr-ratio", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--grad-clip", type=float, default=None)
    ap.add_argument("--target-return", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-episodes", type=int, default=None)
    ap.add_argument("--eval-randomize-start", action="store_true", default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default=None)
    # ---- 调优新增能力 ----
    ap.add_argument(
        "--action-norm",
        action="store_true",
        default=False,
        help="动作 z-score 归一化，回归目标零均值单位方差",
    )
    ap.add_argument(
        "--pretrained-encoder",
        default=None,
        help="预训练编码器权重路径（IQL ckpt 或 DT ckpt），迁移 NatureCNN 主干",
    )
    ap.add_argument(
        "--freeze-encoder-steps",
        type=int,
        default=0,
        help="冻结编码器主干的前 N 步，之后解冻微调（需配合 --pretrained-encoder）",
    )
    ap.add_argument(
        "--qualities",
        nargs="+",
        default=None,
        choices=["expert", "medium", "random"],
        help="离线数据质量配比，如 expert 单独训练（DT 高质量数据往往更优）",
    )
    ap.add_argument(
        "--gamma", type=float, default=None, help="RTG 折扣因子（1.0 为 DT 原论文设定）"
    )
    ap.add_argument(
        "--data", default=None, help="离线数据 hdf5 路径（样本效率实验用数据子集）"
    )
    return ap.parse_args()


def load_config(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    # 命令行覆盖：仅覆盖显式给出的项
    overrides = {
        ("model", "obs_type"): args.obs_type,
        ("model", "K"): args.K,
        ("model", "n_layers"): args.n_layers,
        ("model", "d_model"): args.d_model,
        ("model", "n_heads"): args.n_heads,
        ("model", "dim_feedforward"): args.dim_feedforward,
        ("model", "dropout"): args.dropout,
        ("train", "max_steps"): args.max_steps,
        ("train", "batch_size"): args.batch_size,
        ("train", "learning_rate"): args.learning_rate,
        ("train", "encoder_lr_ratio"): args.encoder_lr_ratio,
        ("train", "weight_decay"): args.weight_decay,
        ("train", "grad_clip"): args.grad_clip,
        ("eval", "target_return"): args.target_return,
        ("train", "eval_every"): args.eval_every,
        ("eval", "episodes"): args.eval_episodes,
        ("eval", "randomize_start"): args.eval_randomize_start,
        ("train", "save_every"): args.save_every,
        ("train", "log_every"): args.log_every,
        ("train", "seed"): args.seed,
        ("train", "device"): args.device,
        ("data", "qualities"): args.qualities,
        ("data", "gamma"): args.gamma,
    }
    for (sec, key), val in overrides.items():
        if val is not None:
            cfg[sec][key] = val
    return cfg


def plot_curves(history, out_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    steps = history["step"]
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(steps, history["loss"], color="#1f77b4", label="action MSE")
    ax1.set_xlabel("step")
    ax1.set_ylabel("MSE", color="#1f77b4")
    ax1.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "loss_curve.png", dpi=120)
    plt.close(fig)
    ev = [x for x in history["eval"] if x["step"] in steps]
    if ev:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(
            [x["step"] for x in ev],
            [x["success_rate"] for x in ev],
            "o-",
            color="#2ca02c",
        )
        ax.set_xlabel("step")
        ax.set_ylabel("success rate")
        ax.set_ylim(-0.05, 1.05)
        fig.tight_layout()
        fig.savefig(Path(out_dir) / "eval_curve.png", dpi=120)
        plt.close(fig)


def main():
    args = parse_args()
    cfg = load_config(args)
    m, d, tr, ev = cfg["model"], cfg["data"], cfg["train"], cfg["eval"]
    device = tr.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(args.out_dir or (OUTPUTS / ("dt_%s_K%d" % (m["obs_type"], m["K"]))))
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    np.random.seed(tr.get("seed", 0))
    torch.manual_seed(tr.get("seed", 0))

    ds = DTSequenceDataset(
        K=m["K"],
        obs_type=m["obs_type"],
        gamma=d.get("gamma", 1.0),
        qualities=d.get("qualities"),
        data_path=args.data,
    )
    print("[data] %s" % json.dumps(ds.stats(), ensure_ascii=False), flush=True)

    # 动作 z-score 统计量：从全部离线动作估计，零均值单位方差稳定回归
    act_mean = act_std = None
    if args.action_norm:
        all_acts = np.concatenate([ep["acts"] for ep in ds.episodes], axis=0)
        act_mean, act_std = all_acts.mean(0), all_acts.std(0)
        print(
            "[data] 动作归一化 mean=%s std=%s"
            % (np.round(act_mean, 3).tolist(), np.round(act_std, 3).tolist()),
            flush=True,
        )

    model = DecisionTransformer(
        obs_type=m["obs_type"],
        K=m["K"],
        d_model=m["d_model"],
        n_heads=m["n_heads"],
        n_layers=m["n_layers"],
        dim_feedforward=m["dim_feedforward"],
        dropout=m["dropout"],
        action_dim=m["action_dim"],
        state_dim=m["state_dim"],
        features_dim=m["features_dim"],
        max_timestep=m["max_timestep"],
        pre_norm=m.get("pre_norm", True),
        action_norm=args.action_norm,
        action_mean=act_mean,
        action_std=act_std,
    ).to(device)
    # 预训练编码器迁移：加载 IQL 视觉主干，前 N 步冻结再解冻微调
    freeze_steps = int(args.freeze_encoder_steps)
    if args.pretrained_encoder:
        loaded, skipped = model.load_encoder_weights(args.pretrained_encoder)
        print(
            "[model] 预训练编码器迁移: 加载 %d 键, 跳过 %d 键" % (loaded, skipped),
            flush=True,
        )
        if freeze_steps > 0:
            n_par = model.freeze_encoder(True)
            print(
                "[model] 编码器冻结前 %d 步（%d 参数），之后微调"
                % (freeze_steps, n_par),
                flush=True,
            )
    # 编码器 LR 为主 LR 的 1/10，避免视觉特征震荡（与 IQL 调参结论一致）
    ratio = tr.get("encoder_lr_ratio", 0.1)
    groups = [
        {"params": model.state_encoder.parameters(), "lr": tr["learning_rate"] * ratio},
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not n.startswith("state_encoder")
            ],
            "lr": tr["learning_rate"],
        },
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=tr.get("weight_decay", 1e-4))
    print(
        "[model] %s device=%s lr=%s enc_lr=%s"
        % (
            json.dumps(model.config, ensure_ascii=False),
            device,
            tr["learning_rate"],
            tr["learning_rate"] * ratio,
        ),
        flush=True,
    )

    env = (
        make_eval_env(
            m["obs_type"],
            ev.get("randomize_start", False),
            ev.get("start_xy_range", 0.03),
        )
        if tr.get("eval_every", 0) > 0
        else None
    )
    history = {"step": [], "loss": [], "grad_norm": [], "eval": []}
    best_success, best_step = -1.0, -1
    unfrozen = freeze_steps <= 0
    t0 = __import__("time").time()
    for step in range(1, tr["max_steps"] + 1):
        # 冻结期结束 -> 解冻编码器开始微调（仅冻结参数组恢复梯度）
        if not unfrozen and step > freeze_steps:
            model.freeze_encoder(False)
            unfrozen = True
            print("[train] step %d 解冻编码器，开始微调" % step, flush=True)
        batch = ds.sample_batch(tr["batch_size"])
        loss, info = model.compute_loss(batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), tr.get("grad_clip", 1.0)
        )
        optimizer.step()
        if step % tr.get("log_every", 100) == 0:
            history["step"].append(step)
            history["loss"].append(info["mse"])
            history["grad_norm"].append(round(float(gnorm), 4))
            print(
                "step %6d | mse %.5f | gnorm %.3f | masked %d | %.1fs"
                % (
                    step,
                    info["mse"],
                    float(gnorm),
                    info["masked_tokens"],
                    __import__("time").time() - t0,
                ),
                flush=True,
            )
        if env is not None and step % tr["eval_every"] == 0:
            metrics = evaluate_dt(
                model,
                env,
                ev.get("episodes", 10),
                ev.get("target_return", 11.0),
                seed=tr.get("seed", 0),
                max_steps=ev.get("max_steps", 50),
            )
            history["eval"].append(dict(step=step, **metrics))
            print(
                "  eval@%d success %.0f%% reward %.3f"
                % (step, 100 * metrics["success_rate"], metrics["mean_episode_reward"]),
                flush=True,
            )
            # 保存最优权重（按成功率为主，奖励做 tie-break）
            best_reward = history.get("best_reward", -1e9)
            is_best = metrics["success_rate"] > best_success or (
                metrics["success_rate"] == best_success
                and metrics["mean_episode_reward"] > best_reward
            )
            if is_best:
                best_success = metrics["success_rate"]
                best_reward = metrics["mean_episode_reward"]
                history["best_reward"] = best_reward
                best_step = step
                model.save(
                    out_dir / "best_model.pt",
                    step=step,
                    extra={
                        "success_rate": best_success,
                        "eval_reward": metrics["mean_episode_reward"],
                    },
                )
                print(
                    "  ★ 新最优权重已保存 @step %d (%.0f%%)"
                    % (step, 100 * best_success),
                    flush=True,
                )
        if step % tr["save_every"] == 0:
            model.save(ckpt_dir / ("dt_%d.pt" % step), step=step)
    model.save(out_dir / "final_model.pt", step=tr["max_steps"])
    print(
        "[train] 最优检查点: step=%d success=%.0f%%" % (best_step, 100 * best_success),
        flush=True,
    )
    if env is not None:
        env.close()

    (out_dir / "history.json").write_text(
        json.dumps({"config": cfg, "history": history}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    plot_curves(history, out_dir)
    print("[done] 产物目录: %s" % out_dir, flush=True)


if __name__ == "__main__":
    main()
