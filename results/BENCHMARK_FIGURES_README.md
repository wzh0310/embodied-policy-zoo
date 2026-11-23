# 统一基准图表说明

全部图由 `scripts/plot_benchmarks.py` 生成，风格统一（matplotlib、tab10 配色、200dpi）。

| 图 | 文件 | 数据来源 | 口径 |
|---|---|---|---|
| 性能对比 | BENCH_PERFORMANCE_BARS.png | outputs/benchmarks/performance/results.json | ±3cm 随机起点、seed 0、100 回合 |
| 样本效率 | BENCH_SAMPLE_EFFICIENCY_BARS.png | outputs/benchmarks/sample_efficiency/results.json | 10/30/100 条 expert 数据、2 万步、统一评估 |
| 泛化性 | BENCH_GENERALIZATION_LINES.png | outputs/benchmarks/generalization/results.json | 起点 ±1/±2/±3cm、每档 50 回合 |
| 学习曲线 | BENCH_LEARNING_CURVES.png | 各算法训练 history.json / progress.csv / CHECKPOINT_CURVE.json | x 轴对数：离线算法为训练步数，PPO 为环境步数；ACT 为 50 种子复评 |

已知限制：BC 训练期无评估记录（日志只有存档事件），学习曲线图中只有收敛后单点
（BC-Vision 26%，见对比报告），故未画线；DT-state 的样本效率曲线受 target_return
标定影响，30 条档 50% 好于 100 条档 20%，引用时须连同口径说明。
