# -*- coding: utf-8 -*-
"""统一接口验收测试（ACT / BC 部分）：lerobot conda 环境运行。

    conda activate lerobot && python test_train_smoke_act.py

每个算法：
  1. cls.train(...) 小步训练（ACT 100 步 / BC 5 步，LeRobot 要求 output_dir 不存在）
  2. load_policy_from_checkpoint 加载新 checkpoint
  3. 统一 eval（2 回合，随机起点关闭）验证接口无报错
"""

import os
import shutil
import sys

REPO = os.path.abspath(os.path.dirname(__file__))
os.chdir(REPO)
sys.path.insert(0, REPO)

OUT = "/data/wzh/robot/outputs/unified_smoke"

_PASS, _FAIL = 0, 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _PASS, _FAIL
    tag = "PASS" if cond else "FAIL"
    if cond:
        _PASS += 1
    else:
        _FAIL += 1
    print("  [%s] %s %s" % (tag, name, detail))


def eval_checkpoint(ckpt_dir: str, tag: str, n_episodes: int = 2) -> None:
    from common.adapters import ACTPolicy  # BCPolicy 继承自 ACTPolicy
    from common.adapters.bc_adapter import BCPolicy
    from common import eval_utils

    cls = BCPolicy if tag == "BC" else ACTPolicy
    pol = cls.load(ckpt_dir)
    check("%s load 成功" % tag, pol.algorithm == tag, pol.algorithm)
    env = eval_utils.make_eval_env("vision", randomize_start=False)
    m = pol.eval(env, n_episodes=n_episodes, seed=123, max_steps=50)
    env.close()
    check("%s eval 返回指标" % tag, m.n_episodes == n_episodes, str(m))


def main() -> int:
    print("=" * 60)
    print("统一接口 train() 冒烟测试（lerobot 环境: ACT / BC）")
    print("=" * 60)

    # ---- [1] ACT 100 步（复用既有冒烟配置，覆盖输出目录）----
    print("\n[1] ACT train 100 steps")
    out = os.path.join(OUT, "act100")
    if os.path.isdir(out):
        shutil.rmtree(out)
    try:
        from common.adapters import ACTPolicy

        ACTPolicy.train(
            config="configs/act_push_cube/act_push_cube.yaml",
            steps=100,
            output_dir=out,
            force=True,
            device="cpu",
        )
        check("ACT 训练完成", os.path.isdir(out), out)
        ckpt = os.path.join(out, "checkpoints", "0100")
        if not os.path.isdir(ckpt):
            import glob

            hits = sorted(glob.glob(os.path.join(out, "checkpoints", "*")))
            ckpt = hits[-1] if hits else out
        eval_checkpoint(ckpt, "ACT")
    except Exception as e:  # noqa: BLE001
        check("ACT 流程", False, "%s: %s" % (type(e).__name__, e))

    # ---- [2] BC 5 步（bc_baseline.yaml + steps 覆盖）----
    print("\n[2] BC train 5 steps")
    out = os.path.join(OUT, "bc5")
    if os.path.isdir(out):
        shutil.rmtree(out)
    try:
        from common.adapters import BCPolicy

        BCPolicy.train(
            config="configs/act_push_cube/bc_baseline.yaml",
            steps=5,
            output_dir=out,
            force=True,
            device="cpu",
        )
        check("BC 训练完成", os.path.isdir(out), out)
        import glob

        hits = sorted(glob.glob(os.path.join(out, "checkpoints", "*")))
        ckpt = hits[-1] if hits else out
        eval_checkpoint(ckpt, "BC")
    except Exception as e:  # noqa: BLE001
        check("BC 流程", False, "%s: %s" % (type(e).__name__, e))

    print("\n" + "=" * 60)
    print("结果: %d 通过, %d 失败" % (_PASS, _FAIL))
    print("=" * 60)
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
