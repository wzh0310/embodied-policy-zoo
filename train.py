#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键训练入口：默认读取 configs/default.yaml 的 train 段。

用法（仓库根目录、对应 conda 环境）：
    python train.py --dry-run                       # 先看会执行什么
    python train.py                                 # 按默认配置训练
    python train.py --config configs/my.yaml        # 换一份配置
    python train.py --set train.args.steps=100      # 临时覆盖单个参数

所有超参数与路径均在 YAML 中维护；本脚本不含训练逻辑，只做分发。
"""

import sys

from _entry_common import dispatch

if __name__ == "__main__":
    sys.exit(dispatch("一键训练入口（配置驱动）", "train"))
