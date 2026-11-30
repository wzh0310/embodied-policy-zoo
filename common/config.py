# -*- coding: utf-8 -*-
"""统一配置加载与合并工具。

约定（与 configs/README.md 一致）：
* 每个算法一份默认 yaml，集中在 ``configs/policies/<algo>.yaml``。
* 支持占位符 ``${STUDIO_LAB_ROOT}`` / ``${OUTPUTS_DIR}``，从环境变量展开。
* ``load_config`` 返回普通 dict；``override`` 用点分隔路径覆盖嵌套字段，
  供命令行 ``--set model.K=30`` 这类覆盖复用。
"""

import os
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import yaml

REPO = Path(__file__).resolve().parents[1]
POLICY_CONFIG_DIR = REPO / "configs" / "policies"

_PLACEHOLDERS = {
    "STUDIO_LAB_ROOT": lambda: os.environ.get(
        "STUDIO_LAB_ROOT", str(REPO.parent / "mujoco-studio-lab")
    ),
    "OUTPUTS_DIR": lambda: os.environ.get("OUTPUTS_DIR", str(REPO.parent / "outputs")),
    "REPO_ROOT": lambda: str(REPO),
}


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        for key, getter in _PLACEHOLDERS.items():
            value = value.replace("${%s}" % key, getter())
        return value
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_config(name_or_path: str) -> Dict[str, Any]:
    """加载配置。``name_or_path`` 可以是算法名（查 configs/policies/）或 yaml 路径。"""
    p = Path(name_or_path)
    if not p.exists():
        candidate = POLICY_CONFIG_DIR / ("%s.yaml" % name_or_path)
        if not candidate.exists():
            raise FileNotFoundError(
                "配置不存在: %s（也尝试了 %s）" % (name_or_path, candidate)
            )
        p = candidate
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError("配置文件顶层必须是映射: %s" % p)
    return _expand(cfg)


def override(cfg: Dict[str, Any], updates: Iterable[Tuple[str, Any]]) -> Dict[str, Any]:
    """按点分隔路径覆盖嵌套字段，如 ``("model.K", 30)``。原地修改并返回 cfg。"""
    for key, value in updates:
        if value is None:
            continue
        parts = key.split(".")
        node = cfg
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value
    return cfg


def parse_sets(items) -> Dict[str, Any]:
    """解析 ``--set a.b=1 c=hello`` 形式的字符串列表为 dict（值做简单字面量推断）。"""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError("--set 需要 key=value 形式: %r" % item)
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError("--set 的 key 不能为空: %r" % item)
        out[k] = _literal(v.strip())
    return out


def _literal(s: str) -> Any:
    low = s.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("null", "none", ""):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    if s[:1] in ("[", "{"):
        try:
            import json

            return json.loads(s)
        except ValueError:
            pass
    return s


def list_configs() -> Dict[str, Path]:
    """列出所有算法默认配置。"""
    if not POLICY_CONFIG_DIR.exists():
        return {}
    return {p.stem: p for p in sorted(POLICY_CONFIG_DIR.glob("*.yaml"))}
