# -*- coding: utf-8 -*-
"""ACT / BC 适配器：包装 LeRobot 生态策略（带 pre/post processor）。

ACT/BC 依赖独立的 ``lerobot`` conda 环境，mujoco 环境无法直接 import。
因此本适配器：
* 把 lerobot 相关 import 全部延迟到 ``load()``/``predict()`` 调用时；
* 在未安装 lerobot 的环境下仍可被 registry 正常导入（只在使用时报错）；
* 复用 ``scripts/eval_act.py`` 的观测构造逻辑（CHW float[0,1] canonical dict）。

ACT 是动作分块策略：一次 forward 输出 chunk 个动作，适配器内部缓存并按步弹出，
``reset()`` 清空分块，保证回合边界不串扰。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from common.base_policy import BasePolicy, EvalMetrics
from common import eval_utils


class ACTPolicy(BasePolicy):
    """ACT（Action Chunking Transformer）策略的 BasePolicy 适配层。"""

    algorithm = "ACT"
    obs_type = "vision"

    def __init__(
        self, policy: Any, pre: Any, post: Any, cfg: Any, device: Optional[str] = None
    ):
        self.policy = policy
        self.pre = pre
        self.post = post
        self.cfg = cfg
        self.device = device or "cpu"
        self._chunk: List[np.ndarray] = []
        # 用类属性默认值（BCPolicy 覆写 algorithm="BC" 时不受父类影响）
        self.algorithm = type(self).algorithm

    # ---------- 观测构造（对齐 scripts/eval_act.py）----------
    def _canonical(self, obs: Any) -> Dict[str, Any]:
        """统一观测 dict（或裸图像 ndarray）-> LeRobot canonical 批次。

        * image：HWC float32 [0,1]（get_unified_obs 已归一化）-> CHW，
          与 eval_act.py 的 ``uint8/255 -> CHW`` 完全等价。
        * state：真实 13 维本体状态。旧版此处填零，与训练观测分布不一致，
          属于评估口径 bug，本版已修复（观测契约统一为 dict(image+state)）。
        """
        import torch

        if isinstance(obs, dict):
            img, state = obs["image"], obs["state"]
        else:  # 兼容裸图像输入（state 缺失时退回零向量，但不推荐）
            img, state = obs, np.zeros((13,), dtype=np.float32)
        img_chw = np.transpose(img, (2, 0, 1)).astype(np.float32)
        dev = torch.device(self.device)
        return {
            "observation.images.main": torch.from_numpy(np.ascontiguousarray(img_chw))
            .unsqueeze(0)
            .to(dev),
            "observation.state": torch.from_numpy(
                np.ascontiguousarray(np.asarray(state, dtype=np.float32))
            )
            .unsqueeze(0)
            .to(dev),
        }

    def reset(self) -> None:
        # LeRobot select_action 内部维护动作分块队列，回合开始重置
        try:
            self.policy.reset()
        except Exception:
            pass
        self._chunk.clear()

    def predict(self, state: Any, deterministic: bool = True) -> np.ndarray:
        import torch

        batch = self.pre(self._canonical(state))
        # select_action 是 LeRobot 推理接口（内部缓存 chunk 并按步弹出），
        # 而 policy.forward 是训练前向（需要 batch 里的 action 标签算 loss）
        with torch.inference_mode():
            out = self.policy.select_action(batch)
        action = self.post(out)
        return np.asarray(action, dtype=np.float32).reshape(-1)

    def eval(
        self,
        env: Any,
        n_episodes: int = 10,
        seed: int = 0,
        max_steps: int = 50,
        **kwargs
    ) -> EvalMetrics:
        m = eval_utils.evaluate(
            env,
            self.predict,
            self.obs_type,
            n_episodes,
            seed,
            max_steps,
            on_reset=self.reset,
        )
        return EvalMetrics(algorithm=self.algorithm, **m)

    def save(self, path: str) -> None:
        # LeRobot 用目录式 checkpoint（pretrained_model/），此处保存其路径引用
        Path(path).write_text(
            str(getattr(self.cfg, "_checkpoint_dir", "")), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str, device: Optional[str] = None, **kwargs) -> "ACTPolicy":
        """从 LeRobot checkpoint 目录加载策略 + pre/post 处理器。

        逻辑对齐 scripts/eval.py 的 load_policy_from_checkpoint，但不再
        ``from scripts.eval_act import``——兄弟仓库 mujoco-studio-lab 有同名
        scripts/eval_act.py 会遮蔽本仓脚本，且其顶层 ``from push_cube_env
        import``（相对导入）必然 ImportError。这里直接用 LeRobot API 加载，
        并以顶层方式导入注册模块 ``lerobot_push_cube_env``（其内部用
        ``pushcube_envs.push_cube_env``，无相对导入问题）完成 push_cube 注册。
        """
        import os
        import sys

        default_studio = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__), "..", "..", "..", "mujoco-studio-lab"
            )
        )
        studio_envs = os.path.join(
            os.environ.get("STUDIO_LAB_ROOT", default_studio), "envs"
        )
        if studio_envs not in sys.path:
            sys.path.insert(0, studio_envs)
        import lerobot_push_cube_env  # noqa: F401  注册 push_cube 环境
        from lerobot.envs import make_env_config
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.factory import (
            make_policy,
            make_pre_post_processors,
        )

        pretrained = os.path.join(path, "pretrained_model")
        if not os.path.isdir(pretrained):
            pretrained = path
        cfg = ACTConfig.from_pretrained(pretrained)
        import torch

        # 设备优先级：显式参数 > checkpoint 自带配置。preprocessor 的归一化
        # 统计量与 checkpoint 训练设备一致，强制换设备会 cuda/cpu 混用报错
        # （如 cpu 训练的 BC 权重在 cuda 上 select_action 崩）。
        cfg.device = device or cfg.device
        env_cfg = make_env_config("push_cube")
        policy = make_policy(cfg=cfg, env_cfg=env_cfg, pretrained_path=pretrained)
        policy.eval()
        pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=pretrained)
        cfg._checkpoint_dir = str(path)
        return cls(policy, pre, post, cfg, device=cfg.device)

    @classmethod
    def train(cls, config: Optional[Dict[str, Any]] = None, **kwargs) -> Any:
        """训练入口：subprocess 调用 scripts/train.py（LeRobot 统一训练入口）。

        ``config`` 可为 dict 或 yaml 路径字符串；steps / batch_size /
        output_dir / device / force / num_workers 等 snake_case -> kebab-case
        透传。须在 lerobot conda 环境下调用。

        为什么用 subprocess 而非 runpy：LeRobot 训练的 DataLoader 用 spawn
        方式创建 worker，子进程需 re-import ``__main__``；runpy 的执行上下文
        与此冲突导致挂起（py-spy 定位 Popen._launch 阻塞）。subprocess 使
        __main__ 恢复为 scripts/train.py 本身，训练进程完全独立。
        """
        import subprocess
        import sys

        merged = {}
        if isinstance(config, str):
            merged["config"] = config
        elif isinstance(config, dict):
            merged.update(config)
        merged.update({k: v for k, v in kwargs.items() if v is not None})
        argv = [sys.executable, "scripts/train.py"]
        for key, val in merged.items():
            if isinstance(val, bool):
                if val:
                    argv += ["--%s" % key.replace("_", "-")]
                continue
            if isinstance(val, (list, tuple)):
                argv += ["--%s" % key.replace("_", "-")] + [str(v) for v in val]
                continue
            argv += ["--%s" % key.replace("_", "-"), str(val)]
        proc = subprocess.run(argv, cwd=str(Path(__file__).resolve().parents[2]))
        if proc.returncode != 0:
            raise RuntimeError("scripts/train.py 退出码 %d" % proc.returncode)
        return merged.get("output_dir")
