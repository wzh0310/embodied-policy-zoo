# 演示素材与可视化图表报告

本文件汇总项目完善阶段的演示与可视化产出，全部基于真实策略 rollout 与训练日志生成。

## 1. 视觉 PPO 任务演示视频

**成片**：`assets/videos/VISION_PPO_DEMO.mp4`

| 属性 | 值 |
|---|---|
| 时长 | 30.0 秒（原始片段放慢 4 倍，动作更易辨认） |
| 分辨率 | 448 × 224（左右各 224 × 224 双视角） |
| 帧数 / 帧率 | 751 帧 / 25 fps，H.264 |
| 编码 | libx264 + yuv420p + faststart |

**内容**：4 个真实视觉 PPO 回合，每帧由策略逐帧推理（4 帧堆叠输入，非开环回放），
片段间用 1 秒黑屏分隔；每帧叠加英文标签标明 SUCCESS / FAILURE 与场景编号。

| 片段 | 场景 | 预期 | 实际 | 完成步数 | 最终距离 |
|---|---|---|---|---|---|
| 1 | 5 | 成功 | 成功 | 38 | 0.0125 m |
| 2 | 7 | 成功 | 成功 | 32 | 0.0275 m |
| 3 | 0 | 失败 | 失败 | 50 | 0.1800 m |
| 4 | 2 | 失败 | 失败 | 50 | 0.2418 m |

成功案例展示策略把立方体推入目标圆盘（距离 < 3 cm）；失败案例展示回合耗尽 50 步后
立方体仍未到达目标（距离 18 cm / 24 cm），体现当前策略在部分随机场景下的局限。
4 个场景均来自 共享泛化场景集，成败结果与原始数据一致（success ids 含 5、7；
0、2 为失败），非人为挑选开环轨迹。

**视角说明**：左 = `global_cam` 第三人称全景，展示机械臂完整推物过程；
右 = `top_cam` 俯视任务视角，与喂给策略的 RGB 观测同源，展示"模型看到的画面 → 输出动作 → 场景变化"。

**首帧预览**：`assets/figures/vision_ppo_demo_preview.png`

**复现**：
```bash
python scripts/record_vision_ppo_demo.py --success-ids 5 7 --failure-ids 0 2 --device cuda
# 放慢并拼接成片（默认 4 倍慢放，可用 --slow-factor 调整）
python scripts/compose_vision_demo.py --slow-factor 4.0
```

## 2. 训练曲线对比图

### 2.1 `assets/figures/TRAINING_CURVES_REWARD.png`

- 上图：视觉 PPO 2M 步训练的成功率曲线。浅红为原始 rollout 成功率，深红为 MA50 滑动平均，
  棕色带点为每 10 万步 checkpoint 的 100 回合评估成功率；灰色虚线为 70% 目标线（未达成）。
- 下图：视觉 PPO checkpoint 的平均回合奖励随步数变化，可见奖励整体上升但波动大，
  在 200 万步处出现明显回落（对应训练末期的策略震荡）。

### 2.2 `assets/figures/TRAINING_CURVES_SUCCESS.png`

三子图分别展示：模仿学习（ACT / BC）随梯度步的成功率、状态 PPO 随环境步的 rollout 成功率、
视觉 PPO 随环境步的成功率，均标注 70% 目标线。直观呈现：

- ACT 在 ~3000 步达峰值 60%，训练成本远低于 RL；
- 状态 PPO 在 12 万步内成功率始终低于 10%；
- 视觉 PPO 用 200 万步才爬升到 30% 左右，样本效率显著低于模仿学习。

图表由 `scripts/plot_training_curves_comparison.py` 从真实日志/JSON 生成，英文标签
（容器 matplotlib 无中文字体）。

## 3. 与既有素材的关系

本仓 `assets/videos/` 下已有一组 ACT 演示（`demo_short.mp4` 等，见 `DEMO_VIDEO_REPORT.md`）。
本次新增的 `VISION_PPO_DEMO.mp4` 是**视觉 PPO 专用**演示，补齐了 RL 侧的可视化证据，
两组视频分别对应模仿学习与强化学习，可用于项目文档中"IL vs RL"的对照展示。
