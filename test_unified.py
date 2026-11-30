# -*- coding: utf-8 -*-
"""统一策略接口单元测试（在容器 mujoco 环境运行）。

覆盖：
1. BasePolicy 抽象方法强制（缺方法无法实例化）
2. 配置加载与占位符展开、override 点路径覆盖
3. registry 工厂列出/创建算法
4. IQL/DT 适配器 load + predict 输出形状正确
5. 统一 EvalMetrics 结构一致
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np

passed = []


def check(name, cond, detail=""):
    if cond:
        passed.append(name)
        print("  PASS", name, detail)
    else:
        print("  FAIL", name, detail)
        raise AssertionError(name)


print("[1] BasePolicy 抽象方法强制")
from abc import ABC
from common.base_policy import BasePolicy, EvalMetrics

try:
    BasePolicy()  # 应抛 TypeError
    check("抽象方法强制", False)
except TypeError:
    check("抽象方法强制", True, "缺方法无法实例化")

m = EvalMetrics(
    algorithm="T",
    n_episodes=10,
    success_rate=0.5,
    success_count=5,
    mean_episode_reward=1.0,
    std_episode_reward=2.0,
    mean_episode_steps=30.0,
)
check(
    "EvalMetrics.to_dict",
    set(m.to_dict().keys())
    >= {"algorithm", "n_episodes", "success_rate", "mean_episode_reward"},
)

print("[2] 配置加载")
from common.config import load_config, override, parse_sets

cfg = load_config("iql")
check("配置加载 iql", cfg.get("algorithm") == "iql")
override(cfg, [("train.learning_rate", 0.002)])
check("点路径覆盖", cfg["train"]["learning_rate"] == 0.002)
check(
    "字面量解析", parse_sets(["a=1", "b=true", "c=x"]) == {"a": 1, "b": True, "c": "x"}
)

print("[3] registry 工厂")
from common.registry import list_policies, make_policy

algos = list_policies()
check("算法列表", set(algos) >= {"iql", "dt", "ppo", "act", "bc"}, str(algos))

print("[4] IQL 适配器 load + predict")
OUT = Path("/data/wzh/robot/outputs")
iql_ck = OUT / "iql/expert_only/checkpoints/iql_10000.pt"
if iql_ck.exists():
    pol = make_policy("iql", str(iql_ck), device="cpu")
    a = pol.predict(np.zeros(13, dtype=np.float32), deterministic=True)
    check(
        "IQL predict 形状",
        np.asarray(a).reshape(-1).shape == (4,),
        "shape=%s" % np.asarray(a).shape,
    )
    check("IQL 动作有限", np.isfinite(a).all())
    check("IQL 是 BasePolicy", isinstance(pol, BasePolicy))
else:
    print("  SKIP IQL 权重不存在")

print("[5] DT 适配器 load + predict")
dt_ck = OUT / "dt/dt_state_gpu_v2/final_model.pt"
if dt_ck.exists():
    pol = make_policy("dt", str(dt_ck), device="cpu", target_return=8.0)
    a = pol.predict(np.zeros(13, dtype=np.float32))
    check("DT predict 形状", np.asarray(a).reshape(-1).shape == (4,))
    check("DT 动作有限", np.isfinite(a).all())
    check("DT 是 BasePolicy", isinstance(pol, BasePolicy))
    pol.reset()
else:
    print("  SKIP DT 权重不存在")

print("[6] PPO 适配器 load")
ppo_ck = OUT / "ppo_state_quickcheck/ppo_state_quickcheck/final_model.zip"
if ppo_ck.exists():
    pol = make_policy("ppo", str(ppo_ck), device="cpu")
    check("PPO 是 BasePolicy", isinstance(pol, BasePolicy))
    check("PPO obs_type", pol.obs_type == "state")
else:
    print("  SKIP PPO 权重不存在")

print("\n全部通过 (%d 项)" % len(passed))
