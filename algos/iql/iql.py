# -*- coding: utf-8 -*-
"""IQL 三大网络与损失函数（离线强化学习，不与环境交互更新价值）。

实现要点（与 docs/IQL实现与调参报告.md 一一对应）：
  * TwinQNetwork: 两个独立 Q 头，输入 [状态特征 z ; 动作 a]，各输出标量 Q。
  * ValueNetwork: 输入 z，输出标量 V。
  * GaussianPolicy: 输入 z，输出对角高斯的均值与 log 标准差；因动作位于
    [-1,1]，用 tanh 压缩保证输出合法，log_prob 带 tanh 雅可比修正。

三个损失（顺序与训练主循环一致）：
  1) V 损失：expectile 回归，u = min(Q1,Q2) - V，权重 |τ - 1(u<0)|。
  2) Q 损失：MSE 回归目标 r + γ(1-done) V(s')，目标 stop-gradient。
  3) π 损失：优势加权 BC，A = min(Q1,Q2) - V，w = exp(clamp(βA))，
     L = -w·logπ(a|s) / w.sum()（权重归一化防数值爆炸）。

特征编码器来自 common.vision_encoder，视觉/状态两路统一 features_dim=256，
保证与 PPO 的对比公平。默认超参：lr 3e-4、γ 0.99、τ 0.7、β 3.0。
"""

import torch
import torch.nn as nn
from torch.distributions import Normal

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from common.vision_encoder import (  # noqa: E402
    MLP,
    ValueHead,
    GaussianPolicyHead,
    make_feature_encoder,
)


class TwinQNetwork(nn.Module):
    """Twin Q：两个独立 MLP，输入 [z,a] -> 标量 Q，取 min 抑制过高估计。"""

    def __init__(self, features_dim=256, action_dim=4, hidden_dims=(256, 256)):
        super().__init__()
        self.q1 = MLP(features_dim + action_dim, 1, hidden_dims=hidden_dims)
        self.q2 = MLP(features_dim + action_dim, 1, hidden_dims=hidden_dims)

    def forward(self, z, a):
        sa = torch.cat([z, a], dim=-1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)

    def min_q(self, z, a):
        q1, q2 = self.forward(z, a)
        return torch.minimum(q1, q2)


class ValueNetwork(nn.Module):
    """状态价值 V(s)：输入 z -> 标量。封装通用 ValueHead 便于统一替换。"""

    def __init__(self, features_dim=256, hidden_dims=(256, 256)):
        super().__init__()
        self.head = ValueHead(features_dim, hidden_dims=hidden_dims)

    def forward(self, z):
        return self.head(z)


class GaussianPolicy(nn.Module):
    """对角高斯策略，tanh 压缩到 [-1,1]，支持 log_prob（含雅可比修正）。

    log_prob 采用“先压缩后修正”：令 a = tanh(x), x ~ N(μ,σ)，则
        logπ(a|z) = logN(x|μ,σ) - Σ log(1 - tanh(x)^2 + eps)
    这样加权 BC 的权重计算与采样分布一致。
    """

    def __init__(
        self,
        features_dim=256,
        action_dim=4,
        hidden_dims=(256, 256),
        log_std_min=-5.0,
        log_std_max=2.0,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.head = GaussianPolicyHead(
            features_dim,
            action_dim,
            hidden_dims=hidden_dims,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
        )

    def forward(self, z, deterministic=False):
        """返回压缩后的动作 a∈[-1,1]；deterministic 时取 tanh(μ)。"""
        mean, log_std = self.head(z)
        if deterministic:
            return torch.tanh(mean)
        x = mean + log_std.exp() * torch.randn_like(mean)
        return torch.tanh(x)

    def log_prob(self, z, action):
        """logπ(a|z)，action 为已压缩到 [-1,1] 的动作。"""
        mean, log_std = self.head(z)
        std = log_std.exp()
        # 反解 tanh，clamp 避免 ±1 处 atanh 爆炸
        a = action.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        x = 0.5 * (torch.log1p(a) - torch.log1p(-a))
        logp = Normal(mean, std).log_prob(x).sum(dim=-1)
        logp -= torch.log(1.0 - a.pow(2) + 1e-6).sum(dim=-1)
        return logp


class IQLAgent:
    """持有编码器 + 三网的 IQL 智能体，提供 update / act / save / load。"""

    def __init__(
        self,
        obs_type="vision",
        features_dim=256,
        action_dim=4,
        state_dim=13,
        in_channels=3,
        learning_rate=3e-4,
        gamma=0.99,
        tau=0.7,
        beta=3.0,
        expectile_clip=20.0,
        device="cpu",
        hidden_dims=(256, 256),
        max_grad_norm=1.0,
        encoder_lr_ratio=0.1,
        adv_normalize=True,
        reward_scale=1.0,
    ):
        """IQL 智能体。

        学习率分组：视觉编码器用 ``learning_rate * encoder_lr_ratio``（默认 1/10），
        价值/策略头用 ``learning_rate``——编码器特征避免震荡，是视觉 IQL 收敛关键。

        数值稳定：优势权重 ``exp(clamp(βA, max=expectile_clip))`` 的指数上限必须远小于
        float32 的 ln(max)≈88（exp(100) 会溢出成 inf → NaN）。默认 clamp 20，
        并对 batch 内优势做标准化（adv_normalize），使权重不受 Q 绝对尺度影响。
        """
        self.obs_type = obs_type
        self.gamma = gamma
        self.tau = tau
        self.beta = beta
        self.expectile_clip = expectile_clip
        self.max_grad_norm = max_grad_norm
        self.encoder_lr_ratio = encoder_lr_ratio
        self.adv_normalize = adv_normalize
        self.reward_scale = reward_scale
        self.device = torch.device(device)

        self.encoder = make_feature_encoder(
            obs_type,
            features_dim=features_dim,
            in_channels=in_channels,
            state_dim=state_dim,
        ).to(self.device)
        self.q_net = TwinQNetwork(features_dim, action_dim, hidden_dims).to(self.device)
        self.v_net = ValueNetwork(features_dim, hidden_dims).to(self.device)
        self.policy = GaussianPolicy(features_dim, action_dim, hidden_dims).to(
            self.device
        )

        self.params = (
            list(self.encoder.parameters())
            + list(self.q_net.parameters())
            + list(self.v_net.parameters())
            + list(self.policy.parameters())
        )
        encoder_lr = learning_rate * encoder_lr_ratio
        self.optimizer = torch.optim.Adam(
            [
                {"params": list(self.encoder.parameters()), "lr": encoder_lr},
                {
                    "params": list(self.q_net.parameters())
                    + list(self.v_net.parameters()),
                    "lr": learning_rate,
                },
                {"params": list(self.policy.parameters()), "lr": learning_rate},
            ],
            lr=learning_rate,
        )
        self.lr = dict(encoder=encoder_lr, value=learning_rate, policy=learning_rate)

        self.config = dict(
            obs_type=obs_type,
            features_dim=features_dim,
            action_dim=action_dim,
            state_dim=state_dim,
            in_channels=in_channels,
            learning_rate=learning_rate,
            gamma=gamma,
            tau=tau,
            beta=beta,
            expectile_clip=expectile_clip,
            hidden_dims=list(hidden_dims),
            encoder_lr_ratio=encoder_lr_ratio,
            adv_normalize=adv_normalize,
            reward_scale=reward_scale,
        )

    # ---------- 编码 ----------
    def _encode(self, obs):
        """obs 张量 -> 特征 z (B,features_dim)。

        视觉路线数据以 NHWC (B,84,84,3) float [0,1] 提供，转 NCHW 后送 CNN；
        状态路线为 (B,13) 直接送 StateEncoder。单样本 (H,W,3)/(13,) 亦可。
        """
        if self.obs_type == "vision":
            if obs.dim() == 3:  # (H,W,3) -> (3,H,W)
                obs = obs.permute(2, 0, 1)
            elif obs.dim() == 4:  # (B,H,W,3) -> (B,3,H,W)
                obs = obs.permute(0, 3, 1, 2)
        return self.encoder(obs.float())

    # ---------- 三网更新（顺序 V -> Q -> π） ----------
    def update_v(self, obs, action):
        """V 损失：expectile 回归拟合 Q 的左分位（τ=0.7）。"""
        with torch.no_grad():
            z = self._encode(obs)
            q_min = self.q_net.min_q(z, action)
        v = self.v_net(self._encode(obs))
        u = q_min - v  # 正差 = 动作优于当前 V
        weight = torch.where(u < 0, 1.0 - self.tau, self.tau)
        loss = (weight * u.pow(2)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
        self.optimizer.step()
        return float(loss.item())

    def update_q(self, obs, action, reward, next_obs, done):
        """Q 损失：MSE 回归 r + γ(1-done)V(s')，目标 stop-gradient。"""
        with torch.no_grad():
            z_next = self._encode(next_obs)
            target = self.reward_scale * reward + self.gamma * (
                1.0 - done
            ) * self.v_net(z_next)
        q1, q2 = self.q_net(self._encode(obs), action)
        loss = ((q1 - target).pow(2) + (q2 - target).pow(2)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
        self.optimizer.step()
        return float(loss.item())

    def update_policy(self, obs, action):
        """π 损失：优势加权行为克隆，w = exp(clamp(βA)) 归一化。"""
        with torch.no_grad():
            z = self._encode(obs)
            adv = self.q_net.min_q(z, action) - self.v_net(z)
            if self.adv_normalize:
                # 优势标准化：消除 Q/V 绝对尺度影响，权重只取决于 batch 内相对好坏
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            log_w = (self.beta * adv).clamp(max=self.expectile_clip)
            w = torch.exp(log_w)
            w = w / w.mean().clamp(min=1e-8)
        logp = self.policy.log_prob(self._encode(obs), action)
        loss = -(w * logp).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
        self.optimizer.step()
        return float(loss.item())

    def update(self, batch):
        """一批依次更新 V/Q/π，返回三个损失字典。

        batch 的值可以是 numpy 数组或 torch 张量，统一转为 device 上的张量。
        """
        b = {}
        for k, v in batch.items():
            t = (
                torch.as_tensor(v, dtype=torch.float32)
                if not torch.is_tensor(v)
                else v.float()
            )
            b[k] = t.to(self.device)
        lv = self.update_v(b["obs"], b["action"])
        lq = self.update_q(b["obs"], b["action"], b["reward"], b["next_obs"], b["done"])
        lp = self.update_policy(b["obs"], b["action"])
        return {"v_loss": lv, "q_loss": lq, "policy_loss": lp}

    # ---------- 推理 ----------
    @torch.no_grad()
    def act(self, obs, deterministic=True):
        """numpy 观测 -> numpy 动作 [-1,1]。obs 形状随 obs_type。

        视觉路线接受 (84,84,3) NHWC 或 (T,84,84,3) 批量；状态接受 (13,)。
        """
        t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if self.obs_type == "vision":
            if t.dim() == 3:  # (H,W,3) -> (1,3,H,W)
                t = t.permute(2, 0, 1).unsqueeze(0)
            elif t.dim() == 4:  # (B,H,W,3) -> (B,3,H,W)
                t = t.permute(0, 3, 1, 2)
        elif t.dim() == 1:  # (13,) -> (1,13)
            t = t.unsqueeze(0)
        z = self.encoder(t)
        a = self.policy(z, deterministic=deterministic)
        return a.cpu().numpy()

    # ---------- 检查点 ----------
    def state_dict(self):
        return {
            "config": self.config,
            "encoder": self.encoder.state_dict(),
            "q_net": self.q_net.state_dict(),
            "v_net": self.v_net.state_dict(),
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)
        return path

    @classmethod
    def load(cls, path, device="cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        agent = cls(
            device=device,
            **{
                k: v
                for k, v in ckpt["config"].items()
                if k in cls.__init__.__code__.co_varnames
            }
        )
        agent.encoder.load_state_dict(ckpt["encoder"])
        agent.q_net.load_state_dict(ckpt["q_net"])
        agent.v_net.load_state_dict(ckpt["v_net"])
        agent.policy.load_state_dict(ckpt["policy"])
        if "optimizer" in ckpt:
            agent.optimizer.load_state_dict(ckpt["optimizer"])
        return agent
