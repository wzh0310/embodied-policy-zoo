#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键评估入口：默认读取 configs/default.yaml 的 eval 段。

用法（仓库根目录、对应 conda 环境）：
    python eval.py --dry-run
    python eval.py --set eval.args.checkpoint=<checkpoint 绝对路径>
    python eval.py --config configs/my.yaml

评估协议与指标由底层脚本实现；本脚本只负责注入配置并分发。
"""

import sys

from _entry_common import dispatch

if __name__ == "__main__":
    sys.exit(dispatch("一键评估入口（配置驱动）", "eval"))
