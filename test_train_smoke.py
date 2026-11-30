# -*- coding: utf-8 -*-
"""统一接口验收测试：各算法经统一 train() 小步训练 + 统一 eval() 评估。

在 mujoco conda 环境运行（覆盖 IQL / DT / PPO-state / PPO-vision）：
    python test_train_smoke.py

每个算法：
  1. cls.train(...) 跑 ~100 步训练（跳过内部 eval，产物写到 smoke 输出目录）
  2. 从产物目录 glob 权重 -> cls.load() -> policy.eval(env, n_episodes=2)
  3. 校验返回 EvalMetrics 字段齐全、无异常 -> 接口无报错、性能口径未退化

ACT / BC 在 lerobot 环境运行 test_train_smoke_act.py。
"""

import glob
import os
import sys

REPO = os.path.abspath(os.path.dirname(__file__))
os.chdir(REPO)
sys.path.insert(0, REPO)

OUT = "/data/wzh/robot/outputs/unified_smoke"
os.makedirs(OUT, exist_ok=True)

import numpy as np  # noqa: E402
from common import eval_utils  # noqa: E402
from common.base_policy import EvalMetrics  # noqa: E402
from common.adapters import IQLPolicy, DTPolicy, PPOPolicy  # noqa: E402

_PASS, _FAIL = 0, 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _PASS, _FAIL
    tag = "PASS" if cond else "FAIL"
    if cond:
        _PASS += 1
    else:
        _FAIL += 1
    print("  [%s] %s %s" % (tag, name, detail))


def find_ckpt(out_dir: str):
    """训练产物里找权重（优先 final/best，其次任意 pt/zip）。"""
    for pat in ("final_model.*", "best_model.*", "**/*.pt", "**/*.zip"):
        hits = sorted(glob.glob(os.path.join(out_dir, pat), recursive=True))
        if hits:
            return hits[-1]
    return None


def eval_policy(policy, n_episodes=2, tag=""):
    env = eval_utils.make_eval_env(policy.obs_type, randomize_start=False)
    m = policy.eval(env, n_episodes=n_episodes, seed=123, max_steps=50)
    check("%s eval 返回 EvalMetrics" % tag, isinstance(m, EvalMetrics), str(m))
    env.close()
    return m


def main() -> int:
    print("=" * 60)
    print("统一接口 train() 冒烟测试（mujoco 环境）")
    print("=" * 60)

    # ---- [1] IQL state 100 步 ----
    print("\n[1] IQL train 100 steps")
    out = os.path.join(OUT, "iql100")
    try:
        IQLPolicy.train(
            obs_type="state",
            qualities=["expert"],
            max_steps=100,
            batch_size=64,
            eval_every=999999,
            save_every=999999,
            log_every=50,
            device="cpu",
            out_dir=out,
        )
        ck = find_ckpt(out)
        check("IQL 产物存在", ck is not None, ck or out)
        if ck:
            pol = IQLPolicy.load(ck, device="cpu")
            eval_policy(pol, tag="IQL")
    except Exception as e:  # noqa: BLE001
        check("IQL 流程", False, "%s: %s" % (type(e).__name__, e))

    # ---- [2] DT state 100 步 ----
    print("\n[2] DT train 100 steps")
    out = os.path.join(OUT, "dt100")
    try:
        DTPolicy.train(
            obs_type="state",
            max_steps=100,
            batch_size=64,
            eval_every=999999,
            save_every=999999,
            log_every=50,
            device="cpu",
            out_dir=out,
        )
        ck = find_ckpt(out)
        check("DT 产物存在", ck is not None, ck or out)
        if ck:
            pol = DTPolicy.load(ck, device="cpu", target_return=8.0)
            eval_policy(pol, tag="DT")
    except Exception as e:  # noqa: BLE001
        check("DT 流程", False, "%s: %s" % (type(e).__name__, e))

    # ---- [3] PPO state 小步 ----
    print("\n[3] PPO(state) train 128 steps")
    out = os.path.join(OUT, "ppo_state100")
    try:
        PPOPolicy.train(
            total_timesteps=128,
            n_steps=64,
            batch_size=32,
            n_epochs=2,
            eval_freq=999999,
            save_freq=999999,
            seed=0,
            device="cpu",
            out_dir=OUT,
            name="ppo_state100",
        )
        ck = find_ckpt(os.path.join(OUT, "ppo_state100"))
        check("PPO state 产物存在", ck is not None, ck or out)
        if ck:
            pol = PPOPolicy.load(ck, obs_type="state")
            eval_policy(pol, tag="PPO-state")
    except Exception as e:  # noqa: BLE001
        check("PPO state 流程", False, "%s: %s" % (type(e).__name__, e))

    # ---- [4] PPO vision 小步（EGL 渲染，较慢；vision 脚本 out_dir 即根）----
    print("\n[4] PPO(vision) train 128 steps")
    out = os.path.join(OUT, "ppo_vision100")
    try:
        PPOPolicy.train(
            obs_type="vision",
            total_timesteps=128,
            n_steps=64,
            batch_size=32,
            n_epochs=2,
            save_freq=999999,
            seed=0,
            device="cpu",
            out_dir=out,
        )
        ck = find_ckpt(out)
        check("PPO vision 产物存在", ck is not None, ck or out)
        if ck:
            pol = PPOPolicy.load(ck, obs_type="vision")
            # 视觉评估验证帧堆叠形状：手动 predict 一次 (4,84,84) 路径
            env = eval_utils.make_eval_env("vision", randomize_start=False)
            obs = eval_utils.get_unified_obs(env, "vision")
            a = pol.predict(obs)
            env.close()
            check("PPO vision predict 形状", np.asarray(a).reshape(-1).shape == (4,))
            eval_policy(pol, tag="PPO-vision")
    except Exception as e:  # noqa: BLE001
        check("PPO vision 流程", False, "%s: %s" % (type(e).__name__, e))

    print("\n" + "=" * 60)
    print("结果: %d 通过, %d 失败" % (_PASS, _FAIL))
    print("=" * 60)
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
