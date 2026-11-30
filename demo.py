#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键演示入口：默认读取 configs/default.yaml 的 demo 段。

用法（仓库根目录、对应 conda 环境）：
    python demo.py --dry-run
    python demo.py --set demo.args.out-dir=results/demo_custom
    python demo.py --config configs/my.yaml

录制/可视化逻辑由底层脚本实现；本脚本只负责注入配置并分发。
"""

import sys

from _entry_common import dispatch

if __name__ == "__main__":
    sys.exit(dispatch("一键演示入口（配置驱动）", "demo"))
