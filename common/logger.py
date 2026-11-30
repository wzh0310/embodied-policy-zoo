# -*- coding: utf-8 -*-
"""统一训练日志规范：所有算法输出相同字段，便于统一画图。

字段契约（每条 step 记录）::

    {"algo": "iql", "step": 1000, "loss": {"q": .., "v": .., "pi": ..},
     "eval": {"success_rate": .., "mean_episode_reward": ..}, "elapsed": ..}

:class:`TrainingLogger` 同时写人类可读文本日志与结构化 ``history.json``，
后者由可视化工具 :mod:`common.visualization` 直接读取绘图。
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrainingLogger:
    """统一训练日志器。

    用法::

        logger = TrainingLogger("iql", out_dir, keys=("q", "v", "pi"))
        for step in ...:
            logger.log_step(step, losses={"q": ..}, elapsed=..)
            if step % 1000 == 0:
                logger.log_eval(step, metrics)   # metrics 为 EvalMetrics 或 dict
        logger.finish()
    """

    def __init__(
        self,
        algo: str,
        out_dir: str,
        loss_keys=(),
        log_every: int = 100,
        eval_every: int = 1000,
    ):
        self.algo = algo
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.loss_keys = tuple(loss_keys)
        self.log_every = int(log_every)
        self.eval_every = int(eval_every)
        self.t0 = time.time()
        self.history: Dict[str, List[Any]] = {
            "step": [],
            "loss": [],
            "eval": [],
            "grad_norm": [],
        }
        self._text = []

    def log_step(
        self,
        step: int,
        losses: Optional[Dict[str, float]] = None,
        grad_norm: Optional[float] = None,
    ) -> None:
        losses = losses or {}
        self.history["step"].append(int(step))
        self.history["loss"].append(
            {k: round(float(losses[k]), 6) for k in self.loss_keys if k in losses}
        )
        self.history["grad_norm"].append(
            None if grad_norm is None else round(float(grad_norm), 6)
        )
        if step % self.log_every == 0:
            loss_str = " ".join(
                "%s %.5f" % (k, losses[k]) for k in self.loss_keys if k in losses
            )
            line = "step %6d | %s | %.1fs" % (
                step,
                loss_str or "-",
                time.time() - self.t0,
            )
            self._text.append(line)
            print(line, flush=True)

    def log_eval(self, step: int, metrics: Any) -> None:
        if hasattr(metrics, "to_dict"):
            metrics = metrics.to_dict()
        row = {"step": int(step)}
        for key in (
            "success_rate",
            "success_count",
            "mean_episode_reward",
            "std_episode_reward",
            "mean_episode_steps",
        ):
            if key in metrics:
                row[key] = metrics[key]
        self.history["eval"].append(row)
        line = "  eval@%d success %.0f%% reward %+.3f" % (
            step,
            100 * row.get("success_rate", 0),
            row.get("mean_episode_reward", 0),
        )
        self._text.append(line)
        print(line, flush=True)

    def finish(self, config: Optional[Dict[str, Any]] = None) -> Path:
        payload = {"algo": self.algo, "config": config or {}, "history": self.history}
        path = self.out_dir / "history.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (self.out_dir / "train.log").write_text(
            "\n".join(self._text) + "\n", encoding="utf-8"
        )
        print("[logger] 产物: %s" % path, flush=True)
        return path
