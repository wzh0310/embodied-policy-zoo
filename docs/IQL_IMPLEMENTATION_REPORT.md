# IQL 核心网络与训练评估管线实现报告

本报告对应离线 RL 阶段的两项工作：IQL 三大网络与损失函数实现、离线训练与评估管线开发。
环境复用 `mujoco` conda（torch 2.6.0+cu124，CUDA 可用），新增模块全部提交到
`embodied-policy-zoo` 仓库。

## 1. 交付文件

| 文件 | 职责 |
|---|---|
| `common/vision_encoder.py` | 公共视觉主干（NatureCNN，features_dim=256）+ 状态编码器 + MLP 价值头/高斯策略头 |
| `common/__init__.py` | 公共组件导出 |
| `algos/iql/iql.py` | TwinQ / V / GaussianPolicy 三网，Q/V/π 三损失，`IQLAgent`（update/act/save/load） |
| `algos/iql/replay_buffer.py` | 离线 batch 采样器（轨迹内构造 s→s' 转移，零环境交互） |
| `algos/iql/train_iql.py` | 离线训练主循环（V→Q→π 依次更新），每 1000 步评估，检查点 + 损失/评估曲线 |
| `algos/iql/eval_iql.py` | 环境评估（10 回合成功率/奖励），检查点加载，动作反归一化 |
| `algos/iql/infer_iql.py` | 单条轨迹推理，输出逐帧 JSON + 双视角 MP4 |
| `docs/IQL_IMPLEMENTATION_REPORT.md` | 本报告 |

## 2. 公共组件抽取（复用 PPO 编码器）

第 5-6 周视觉 PPO 用 SB3 `CnnPolicy` + `NatureCNN`（84×84 → 256 维）。本次将该主干
抽成公共模块 `common.vision_encoder.NatureVisionEncoder`，结构与 SB3 完全一致：

```
Conv(C,32,k8,s4) → Conv(32,64,k4,s2) → Conv(64,64,k3,s1) → Flatten → Linear(256) → ReLU
```

- 正交初始化（`gain=sqrt(2)`）与 SB3 一致；输入 CHW float [0,1]。
- 新增 `StateEncoder`（13→256）供状态路线消融，保证视觉/状态两路头部输入都是 256 维，
  对比公平。
- 新增通用 `MLP` / `ValueHead` / `GaussianPolicyHead`，Q/V/策略三网共享“头”定义，
  避免各算法重复实现导致特征维度漂移。
- PPO 侧保持原样（仍用 SB3 CnnPolicy），公共模块作为 IQL 及后续算法的统一主干，
  不破坏已验证的在线 RL 结果。

## 3. 三大网络与损失函数

实现严格对齐 `docs/IQL_THEORY.md`：

1. **TwinQNetwork**：两个独立 MLP，输入 `[z; a]`（256+4 维）各输出标量 Q，`min_q` 取
   较小值抑制过高估计。
2. **ValueNetwork**：输入 z（256 维）输出标量 V。
3. **GaussianPolicy**：输入 z 输出对角高斯 (μ, σ)，tanh 压缩到 [-1,1]；`log_prob`
   含 tanh 雅可比修正 `logN(x|μ,σ) − Σlog(1−tanh²x+eps)`，保证加权 BC 权重与采样分布一致。

三个损失（训练每步按 V→Q→π 顺序更新，梯度裁剪 max_norm=1.0）：

| 网络 | 损失 | 公式 | 关键实现 |
|---|---|---|---|
| V | expectile 回归 | `L2^τ(minQ−V)`，权重 `|τ−1(u<0)|` | τ=0.7，Q 目标 stop-gradient |
| Q | TD MSE | `MSE(Q, r+γ(1−d)V(s'))` | γ=0.99，V 目标 stop-gradient |
| π | 优势加权 BC | `−exp(βA)·logπ(a\|s)`，归一化 | β=3.0，权重 `exp(clamp(βA))` 防爆炸 |

优化器 Adam，学习率 3e-4，三网与编码器共用同一优化器（分步 update，每步只更新对应网络
梯度——通过分别 `zero_grad`/`backward`/`step` 实现）。

## 4. 训练与评估管线

- **离线采样器**：从 HDF5 读混合质量轨迹（expert 50 / medium 100 / random 50，共 8527 条
  转移），按轨迹边界构造 `(s,a,r,s',done)`，末步 `s'=s, done=1` 避免跨轨迹错误 bootstrap。
  视觉图像预归一化到 [0,1] NHWC。
- **训练主循环**：纯离线采样，无环境交互；每步依次更新 V/Q/π 并记录三个损失；每 1000 步
  在 MuJoCo 跑 10 回合评估成功率与奖励；每 5000 步（及末步）保存检查点。历史写入
  `history.json`，曲线 `loss_curves.png` / `eval_curves.png`。
- **评估脚本**：`eval_iql.py` 复用 `utils/evaluate.py` 口径；策略输出 [-1,1] 按数据集 meta
  反归一化到环境动作（位置增量 ±0.02m、gripper 0/1）；视觉取 84×84×3 top_cam RGB，
  状态取 13 维 state。
- **推理脚本**：`infer_iql.py` 跑单条轨迹，输出逐帧奖励/距离 JSON 与 global+top 双视角 MP4。

## 5. 冒烟测试（验证管线可用，非最终性能）

在 `mujoco` 环境、`OMP_NUM_THREADS=2`、`device=cpu` 下：

- 单元：视觉/状态编码器输出 (B,256)；Q/V/π 前向与 log_prob 形状正确；save/load 往返成功。
- 状态路线 210 步 + 每 100 步评估：损失从 Q≈3.25/V≈0.09/π≈134 下降，评估与检查点正常。
- 视觉路线 110 步 + 评估 + 独立评估/推理：全程约 9 秒，产出 `final_model.pt`、
  `history.json`、曲线 PNG、评估 JSON、推理轨迹 JSON 与双视角 MP4。
- 冒烟训练仅百余步，**成功率为 0% 属预期**（IQL 需数千至数万步收敛），本阶段仅验证代码
  正确性；完整训练用 `--max-steps` 与 `--device cuda` 启动。

## 6. 一键启动命令

```bash
source /opt/miniconda3/etc/profile.d/conda.sh && conda activate mujoco
cd /data/wzh/robot/embodied-policy-zoo

# 视觉路线（主）：5 万步，batch 256，GPU
python algos/iql/train_iql.py --obs-type vision --max-steps 50000 \
    --batch-size 256 --device cuda --eval-every 1000 --save-every 5000

# 状态路线（消融）
python algos/iql/train_iql.py --obs-type state --max-steps 20000 --device cuda

# 评估 / 推理
python algos/iql/eval_iql.py --ckpt <final_model.pt> --episodes 10
python algos/iql/infer_iql.py --ckpt <final_model.pt> --seed 5 \
    --out assets/videos/iql_demo.mp4
```
