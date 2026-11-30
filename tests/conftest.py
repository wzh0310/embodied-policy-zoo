# -*- coding: utf-8 -*-
"""测试环境准备：本仓路径 + 兄弟仓库 envs 路径 + 离屏渲染。"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.paths import setup_sys_path  # noqa: E402

setup_sys_path()
# setup_sys_path 会把兄弟仓库路径插到最前，其中也有同名 utils/ 包；
# 归位本仓根，避免 utils.actions 被兄弟仓库的 utils 遮蔽。
while str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))
