# -*- coding: utf-8 -*-
"""统一评估入口：所有算法用同一条命令评估。

用法::

    python scripts/eval_unified.py --algo iql --ckpt <path.pt> \
        --episodes 100 --randomize-start --out eval.json
    python scripts/eval_unified.py --algo dt --ckpt <path.pt> \
        --target-return 8 --episodes 100 --randomize-start
    python scripts/eval_unified.py --algo ppo --ckpt <path.zip> --episodes 30

输出统一的 EvalMetrics JSON，可直接横向对比。
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from envs.paths import setup_sys_path, renderer_env  # noqa: E402
for _k, _v in renderer_env().items():
    os.environ.setdefault(_k, _v)
setup_sys_path()

from common.registry import make_policy, list_policies  # noqa: E402
from common.eval_utils import make_eval_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="统一策略评估（所有算法同一接口）")
    ap.add_argument("--algo", required=True, help="算法名: %s" % ", ".join(list_policies()))
    ap.add_argument("--ckpt", required=True, help="权重路径")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--randomize-start", action="store_true")
    ap.add_argument("--start-xy-range", type=float, default=0.03)
    ap.add_argument("--target-return", type=float, default=None,
                    help="DT 专用：目标回报（省略则用权重内标定值）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.episodes < 1:
        ap.error("--episodes 必须 >= 1")
    if args.max_steps < 1:
        ap.error("--max-steps 必须 >= 1")
    if args.start_xy_range < 0:
        ap.error("--start-xy-range 不能为负")
    if not Path(args.ckpt).exists():
        ap.error("权重文件不存在: %s" % args.ckpt)

    kwargs = {}
    if args.device:
        kwargs["device"] = args.device
    if args.target_return is not None:
        kwargs["target_return"] = args.target_return
    policy = make_policy(args.algo, args.ckpt, **kwargs)

    env = make_eval_env(policy.obs_type, args.randomize_start,
                        args.start_xy_range)
    metrics = policy.eval(env, n_episodes=args.episodes, seed=args.seed,
                          max_steps=args.max_steps)
    env.close()

    print("=" * 60)
    print(metrics)
    print("=" * 60)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics.to_dict(), indent=2,
                                  ensure_ascii=False), encoding="utf-8")
        print("结果已写入: %s" % out)


if __name__ == "__main__":
    main()
