# -*- coding: utf-8 -*-
"""Decision Transformer：把离线 RL 变成回报条件的因果序列建模。

序列组织（与 docs/DT实现与调优报告.md 一致）
-------------------------------------
每个时间步 t 产生 3 个 token，顺序为 ``R_t, s_t, a_t``，整个上下文展开为
``R_1, s_1, a_1, R_2, s_2, a_2, ...``，长度 3K。四路嵌入相加：

* 回报嵌入 R_t  : Linear(1, d_model)
* 状态嵌入 s_t  : 公共 256 维视觉/状态编码器 + Linear(256, d_model)
* 动作嵌入 a_t  : Linear(action_dim, d_model)
* 时间步嵌入    : nn.Embedding(max_timestep, d_model)，按 t 加到三个 token 上
* 序列位置嵌入  : nn.Embedding(3K, d_model)，按 token 在序列中的位置相加

因果 Transformer 解码器复用 ACT（``lerobot.policies.act.modeling_act``）的
``MultiheadAttention + FFN + LayerNorm`` 层结构（pre-norm、Xavier 初始化），
但只用 self-attention + 严格下三角因果掩码（不含对角线之上的未来 token），
保证自回归性：``a_t`` 的预测只能看到 ``R_{<=t}, s_{<=t}, a_{<t}`` 的信息。

损失**只在动作位置**计算：对 ``out[:, 2::3]`` 过动作头回归 ``a_t``，
MSE 损失按 padding mask 加权（padding 位 mask=0 不计入）。

推理：:meth:`DecisionTransformer.get_action` 接收左 padding 的上下文
（长度 K 的 rtg/states/actions/timesteps/mask），取最后一步动作位置的
Transformer 输出回归动作。动作保持 [-1,1] 归一化，与外部反归一化对接。

用法
----
    model = DecisionTransformer(obs_type="state", K=20)
    loss = model.compute_loss(batch)        # batch 来自 DTSequenceDataset
    act = model.get_action(ctx)             # ctx: dict 同上，batch 维可省
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from common.vision_encoder import make_feature_encoder  # noqa: E402


class CausalTransformerLayer(nn.Module):
    """ACT 风格 Transformer 层（MHA + FFN + LayerNorm，pre-norm），加因果掩码。

    与 ACTEncoderLayer 的差异仅两点：
      1) batch_first=True（DT 序列是 (B, 3K, d)）；
      2) forward 接受 attn_mask（因果掩码）与 key_padding_mask（padding 位）。
    """

    def __init__(
        self, d_model, n_heads, dim_feedforward=256, dropout=0.1, pre_norm=True
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        self.pre_norm = pre_norm

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        y, _ = self.self_attn(
            x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask
        )
        x = skip + self.dropout1(y)
        skip = x
        if self.pre_norm:
            x = self.norm2(x)
        else:
            x = self.norm1(x)
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = skip + self.dropout2(x)
        if not self.pre_norm:
            x = self.norm2(x)
        return x


class DecisionTransformer(nn.Module):
    """回报条件的因果 Transformer 策略。"""

    def __init__(
        self,
        obs_type="state",
        K=20,
        d_model=128,
        n_heads=4,
        n_layers=3,
        dim_feedforward=256,
        dropout=0.1,
        action_dim=4,
        state_dim=13,
        features_dim=256,
        max_timestep=4096,
        pre_norm=True,
        shift_action_input=True,
        action_norm=False,
        action_mean=None,
        action_std=None,
    ):
        super().__init__()
        self.obs_type = obs_type
        self.K = int(K)
        self.d_model = int(d_model)
        self.action_dim = int(action_dim)
        self.seq_len = 3 * self.K
        # 动作槽填上一时刻动作 a_{t-1}，预测目标为 a_t：
        # 避免 a_t 通过输入 token 的残差连接被自身读到（平凡复制），
        # 同时保留动作历史供后续步决策。与 eval_dt 的上下文构造一致。
        self.shift_action_input = bool(shift_action_input)

        # --- 动作归一化（可选，对外部评估接口透明）---
        # 环境动作本身在 [-1,1]，但分布均值明显偏移（实测 dim0 均值 0.67）。
        # z-score 化让回归目标零均值单位方差，梯度尺度更稳；推理端再反归一化
        # 回 [-1,1]，因此 eval_dt.denorm_action 与外部接口无需改动。
        self.action_norm = bool(action_norm)
        am = (
            np.zeros(action_dim, dtype=np.float32)
            if action_mean is None
            else np.asarray(action_mean, dtype=np.float32)
        )
        ast = (
            np.ones(action_dim, dtype=np.float32)
            if action_std is None
            else np.asarray(action_std, dtype=np.float32)
        )
        ast = np.clip(ast, 1e-3, None)  # 防止方差塌陷除零
        self.register_buffer("action_mean", torch.as_tensor(am))
        self.register_buffer("action_std", torch.as_tensor(ast))

        # --- 状态特征：复用 IQL/PPO 共享编码器（视觉 NatureCNN 或状态 MLP）---
        self.state_encoder = make_feature_encoder(
            obs_type, features_dim=features_dim, state_dim=state_dim
        )
        self.state_proj = nn.Linear(features_dim, d_model)
        # --- 回报 / 动作 / 时间步 / 序列位置嵌入 ---
        self.rtg_embed = nn.Linear(1, d_model)
        self.action_embed = nn.Linear(action_dim, d_model)
        self.time_embed = nn.Embedding(max_timestep, d_model)
        self.pos_embed = nn.Embedding(self.seq_len, d_model)

        # --- ACT 风格因果解码器 ---
        self.blocks = nn.ModuleList(
            [
                CausalTransformerLayer(
                    d_model, n_heads, dim_feedforward, dropout, pre_norm
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.action_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, action_dim)
        )
        self.action_head[-1].weight.data.mul_(0.01)  # 初期动作接近 0，稳训练

        # 严格因果掩码（float 类型，与 key_padding_mask 一致避免类型不匹配告警）：
        # attn_mask[i,j] = -inf 表示 i 不能看 j（未来位置，上三角 diagonal=1）。
        # 配合 shift_action_input（动作槽是 a_{t-1}），a_t 预测位置看不到 a_t 本身。
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.full((self.seq_len, self.seq_len), float("-inf")), diagonal=1
            ),
        )

        # Transformer 部分 Xavier 初始化（与 ACT 的 _reset_parameters 一致）；
        # 视觉主干保持其正交初始化不动。
        for m in list(self.blocks) + [
            self.state_proj,
            self.rtg_embed,
            self.action_embed,
            self.time_embed,
            self.pos_embed,
        ]:
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(m.weight)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)

        self.config = dict(
            obs_type=obs_type,
            K=self.K,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            action_dim=action_dim,
            state_dim=state_dim,
            features_dim=features_dim,
            max_timestep=max_timestep,
            pre_norm=pre_norm,
            shift_action_input=self.shift_action_input,
            action_norm=self.action_norm,
            action_mean=self.action_mean.cpu().numpy().tolist(),
            action_std=self.action_std.cpu().numpy().tolist(),
        )

    # ------------------------------------------------------------------
    def _embed_states(self, states):
        """(B,K,...) -> (B,K,d_model)；视觉 NHWC -> CHW 后送共享 CNN。"""
        B, K = states.shape[:2]
        if self.obs_type == "vision":
            # 输入来自 DTSequenceDataset：float32 [0,1] NHWC (B,K,84,84,3)
            # -> CHW 后送共享 CNN。reshape 用动态维度兼容非 84×84 输入。
            C, H, W = states.shape[-1], states.shape[-3], states.shape[-2]
            x = states.permute(0, 1, 4, 2, 3).contiguous().reshape(B * K, C, H, W)
        else:
            x = states.reshape(B * K, -1)
        z = self.state_encoder(x)
        return self.state_proj(z).view(B, K, self.d_model)

    def _build_tokens(self, states, actions, rtg, timesteps, mask):
        """三元组 token 化 -> (B,3K,d) 与 (B,3K) 的 key padding mask。"""
        B, K = rtg.shape[0], rtg.shape[1]
        s = self._embed_states(states)  # (B,K,d)
        a = self.action_embed(actions)  # (B,K,d)
        r = self.rtg_embed(rtg)  # (B,K,d)
        t = self.time_embed(
            timesteps.long().clamp(0, self.time_embed.num_embeddings - 1)
        )
        # 时间步嵌入加到每个三元组的三个 token 上
        r, s, a = r + t, s + t, a + t
        tokens = torch.stack((r, s, a), dim=2).reshape(
            B, self.seq_len, self.d_model
        )  # (B,3K,d)：R,s,a 交错
        pos = self.pos_embed(torch.arange(self.seq_len, device=tokens.device))
        tokens = tokens + pos.unsqueeze(0)  # (B,3K,d) + (1,3K,d)
        # 每个时间步的 mask 复制 3 次分配给 R/s/a 三个 token。
        valid = mask.repeat_interleave(3, dim=1).bool()  # (B,3K)
        # 用 float key_padding_mask：有效位 0，padding 位 -1e4（有限值）。
        # 关键：不能用 bool（全屏蔽行 -> softmax(-inf) -> NaN）。评估初期
        # 有效步很少时会出现某 query 的所有 key 都被屏蔽，float 有限值可
        # 保证 softmax 有限，从根本上杜绝 NaN（Transformer 经典陷阱）。
        key_pad = torch.zeros_like(valid, dtype=torch.float32)
        key_pad.masked_fill_(~valid, -1e4)
        return tokens, key_pad

    def forward(self, states, actions, rtg, timesteps, mask):
        """完整前向，返回 (B,K,action_dim) 的动作预测（每个时间步一个）。"""
        tokens, key_pad = self._build_tokens(states, actions, rtg, timesteps, mask)
        if tokens.shape[1] != self.seq_len:
            raise ValueError(
                "序列长度 %d != 3K=%d；请用 K=%d 的数据集"
                % (tokens.shape[1], self.seq_len, self.K)
            )
        x = tokens
        for blk in self.blocks:
            x = blk(x, attn_mask=self.causal_mask, key_padding_mask=key_pad)
        x = self.ln_f(x)
        # 只在动作位置取特征：R1,s1,a1,R2,s2,a2,... -> a 位于下标 2,5,8,...
        return self.action_head(x[:, 2::3, :])  # (B,K,action_dim)

    def compute_loss(self, batch):
        """batch -> (loss, dict)；仅在 mask=1 的动作位置算 MSE。"""
        states = torch.as_tensor(batch["states"], dtype=torch.float32)
        actions = torch.as_tensor(batch["actions"], dtype=torch.float32)
        rtg = torch.as_tensor(batch["rtg"], dtype=torch.float32)
        t = torch.as_tensor(batch["timesteps"], dtype=torch.long)
        mask = torch.as_tensor(batch["mask"], dtype=torch.float32)
        device = next(self.parameters()).device
        states, actions, rtg, t, mask = (
            x.to(device) for x in (states, actions, rtg, t, mask)
        )
        # 动作 token 填 a_{t-1}（首步填 0），预测目标仍是 a_t。
        # 这样因果位置 a_t 看不到自己的动作，杜绝平凡复制；与 eval 上下文一致。
        if self.shift_action_input:
            act_in = torch.cat(
                (torch.zeros_like(actions[:, :1]), actions[:, :-1]), dim=1
            )
        else:
            act_in = actions
        # 动作归一化：输入 token 与回归目标都做 z-score，eval 端推理后再还原。
        if self.action_norm:
            act_in = (act_in - self.action_mean) / self.action_std
            actions = (actions - self.action_mean) / self.action_std
        pred = self(states, act_in, rtg, t, mask)
        diff = (pred - actions) ** 2
        per_dim = (diff * mask.unsqueeze(-1)).sum(dim=(0, 2))
        denom = (mask.sum() * self.action_dim).clamp(min=1.0)
        loss = per_dim.sum() / denom
        return loss, {
            "mse": round(float(loss.detach()), 6),
            "masked_tokens": int(mask.sum().item()),
        }

    @torch.no_grad()
    def get_action(self, states, actions, rtg, timesteps, mask):
        """自回归单步推理：取上下文最后一步动作位置的预测。

        输入形状 ``(K,...)`` 或 ``(1,K,...)``；动作槽 ``actions`` 由调用方
        填入上一时刻动作（或占位零），保证与训练分布一致。
        """
        self.eval()

        def _b(x):
            t = torch.as_tensor(x, dtype=torch.float32)
            # (K,) 或 (K,F) 的单样本 -> 补 batch 维成 (1,K[,F])
            if t.dim() >= 1 and t.shape[0] == self.K and t.dim() <= 2:
                t = t.unsqueeze(0)
            return t

        states = torch.as_tensor(states, dtype=torch.float32)
        # 期望 (B,K,...)：视觉单样本 (K,H,W,C)=4维，状态单样本 (K,D)=2维
        if self.obs_type == "vision" and states.dim() == 4:
            states = states.unsqueeze(0)
        elif self.obs_type == "state" and states.dim() == 2:
            states = states.unsqueeze(0)
        actions = _b(actions)
        rtg = _b(rtg)
        t = torch.as_tensor(timesteps, dtype=torch.long).unsqueeze(0)
        m = torch.as_tensor(mask, dtype=torch.float32).unsqueeze(0)
        device = next(self.parameters()).device
        states, actions, rtg, t, m = (
            x.to(device) for x in (states, actions, rtg, t, m)
        )
        if self.action_norm:
            actions = (actions - self.action_mean) / self.action_std
        pred = self(states, actions, rtg, t, m)
        a = pred[0, -1].cpu().numpy()
        if self.action_norm:
            a = a * self.action_std.cpu().numpy() + self.action_mean.cpu().numpy()
        return a

    def load_encoder_weights(self, path, strict_size=True):
        """从外部权重加载共享编码器主干（用于视觉预训练迁移/冻结微调）。

        支持两类权重：
          1) IQL 检查点：顶层 ``encoder`` 为 OrderedDict（NatureCNN 主干）；
          2) 本 DT 检查点：``model`` 为完整 state_dict，取 state_encoder.*。
        只加载形状匹配的键；返回 (加载数, 跳过数)。
        """
        ck = torch.load(path, map_location="cpu", weights_only=False)
        device = next(self.parameters()).device
        src = None
        if "encoder" in ck and isinstance(ck["encoder"], dict):
            src = ck["encoder"]  # IQL: 裸 encoder state_dict
        elif "model" in ck:
            src = {
                k[len("state_encoder.") :]: v
                for k, v in ck["model"].items()
                if k.startswith("state_encoder.")
            }
        if not src:
            raise ValueError("权重中没有可迁移的编码器: %s" % path)
        own = self.state_encoder.state_dict()
        loaded, skipped = 0, 0
        tgt = {}
        for k, v in src.items():
            if k in own and tuple(v.shape) == tuple(own[k].shape):
                tgt[k] = v.to(device)
                loaded += 1
            else:
                skipped += 1
        self.state_encoder.load_state_dict(tgt, strict=False)
        return loaded, skipped

    def freeze_encoder(self, freeze=True):
        """冻结/解冻共享编码器主干（前 1w 步冻结，之后微调用）。"""
        for p in self.state_encoder.parameters():
            p.requires_grad_(not freeze)
        return int(sum(p.numel() for p in self.state_encoder.parameters()))

    def save(self, path, step=0, extra=None):
        torch.save(
            {
                "model": self.state_dict(),
                "config": self.config,
                "step": int(step),
                "extra": extra or {},
            },
            path,
        )

    @classmethod
    def load(cls, path, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = dict(ckpt["config"])
        # 向后兼容：旧版权重没有 action_norm / action_mean / action_std。
        # 缺失时退化为不归一化（action_norm=False，均值0/方差1），与旧行为一致。
        legacy = "action_mean" not in ckpt["model"] or "action_std" not in ckpt["model"]
        if legacy:
            cfg["action_norm"] = False
        model = cls(**cfg).to(device)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        # 只允许缺失归一化缓冲区；其他缺失键视为真正不兼容
        allowed_missing = {"action_mean", "action_std"} if legacy else set()
        real_missing = [k for k in missing if k not in allowed_missing]
        if real_missing or unexpected:
            raise RuntimeError(
                "DT 权重不兼容: missing=%s unexpected=%s"
                % (real_missing, list(unexpected))
            )
        model.eval()
        return model, ckpt
