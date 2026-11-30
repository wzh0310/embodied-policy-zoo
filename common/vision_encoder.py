# -*- coding: utf-8 -*-
"""公共视觉编码器与 MLP 头（跨算法统一复用）。

背景
----
第 5-6 周视觉 PPO 用 SB3 ``CnnPolicy`` + ``NatureCNN``（features_dim=256）把
84×84 观测编码为 256 维隐向量。为了让离线 IQL 与在线 PPO 的特征提取口径一致、
对比实验公平，本模块把这套主干抽出来作为公共组件：

* :class:`NatureVisionEncoder` —— 与 SB3 NatureCNN 结构一致的三层卷积主干
  （Conv 8-4-3 / 32-64-64 / ReLU / Flatten / Linear），输入 CHW float [0,1]，
  输出 ``features_dim`` 维（默认 256）。
* :class:`StateEncoder` —— 13 维低维状态的对照编码器（线性映射到 features_dim），
  供 state-route 消融使用，保证视觉/状态两路头部输入维度完全相同。
* :class:`MLP` / :class:`ValueHead` / :class:`GaussianPolicyHead` —— 通用价值头与
  高斯策略头，Q/V/策略三网共享同一套“头”定义，避免各算法各写一份导致维度漂移。

所有线性/卷积层用正交初始化（与 SB3 一致），保证训练初期尺度稳定。

用法
----
    enc = make_feature_encoder("vision", features_dim=256, in_channels=3)
    z = enc(images)              # (B,3,84,84) -> (B,256)
    v = ValueHead(256)(z)        # (B,256) -> (B,)
    mean, log_std = GaussianPolicyHead(256, action_dim=4)(z)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _orthogonal_init(module, gain=1.0):
    """SB3 风格正交初始化（卷积 / 线性）。"""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(module.weight.data, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)


class MLP(nn.Module):
    """通用多层感知机：Linear -> activation -> ... -> Linear（末层无激活）。"""

    def __init__(
        self,
        input_dim,
        output_dim,
        hidden_dims=(256, 256),
        activation=nn.ReLU,
        gain=math.sqrt(2),
    ):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(activation())
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)
        self.apply(lambda m: _orthogonal_init(m, gain=gain))
        # 末层用较小增益，避免 Q/V 初值过大
        _orthogonal_init(self.net[-1], gain=1.0)

    def forward(self, x):
        return self.net(x)


class NatureVisionEncoder(nn.Module):
    """与 SB3 NatureCNN 等价的卷积主干，输入 (B,C,H,W) CHW float [0,1]。

    结构：Conv(C,32,8,s4) -> Conv(32,64,4,s2) -> Conv(64,64,3,s1)
          -> Flatten -> Linear(features_dim) -> ReLU
    对 84×84 输入展平后为 64×7×7=3136，再映射到 features_dim。
    """

    def __init__(self, in_channels=3, features_dim=256):
        super().__init__()
        self.in_channels = in_channels
        self.features_dim = features_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.flatten = nn.Flatten()
        # 84×84 -> 7×7×64；用惰性层兼容其他输入尺寸
        self.linear = nn.Linear(64 * 7 * 7, features_dim)
        self.apply(lambda m: _orthogonal_init(m, gain=math.sqrt(2)))
        _orthogonal_init(self.linear, gain=math.sqrt(2))

    def forward(self, obs):
        if obs.dim() == 3:  # 单样本 (C,H,W) -> (1,C,H,W)
            obs = obs.unsqueeze(0)
        if obs.shape[-1:] != torch.Size([84]) or obs.shape[-2] != 84:
            # 非 84×84 时动态推导一次线性层（仅需一次）
            with torch.no_grad():
                n = self.cnn(obs[:1]).reshape(1, -1).shape[1]
            if n != self.linear.in_features:
                self.linear = nn.Linear(n, self.features_dim).to(obs.device)
                _orthogonal_init(self.linear, gain=math.sqrt(2))
        z = self.linear(self.flatten(self.cnn(obs)))
        return F.relu(z)


class StateEncoder(nn.Module):
    """13 维状态对照编码器：Linear -> ReLU -> Linear，输出 features_dim。"""

    def __init__(self, state_dim=13, features_dim=256, hidden_dim=256):
        super().__init__()
        self.state_dim = state_dim
        self.features_dim = features_dim
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, features_dim),
            nn.ReLU(),
        )
        self.apply(lambda m: _orthogonal_init(m, gain=math.sqrt(2)))

    def forward(self, obs):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        return self.net(obs)


class ValueHead(nn.Module):
    """标量价值头：feature (B,F) -> (B,) 或 (B,1)。"""

    def __init__(self, features_dim, hidden_dims=(256, 256)):
        super().__init__()
        self.mlp = MLP(features_dim, 1, hidden_dims=hidden_dims)

    def forward(self, z):
        return self.mlp(z).squeeze(-1)


class GaussianPolicyHead(nn.Module):
    """对角高斯策略头：feature -> 动作均值 + log 标准差。

    动作维度与数据集一致（4 维 [-1,1]）。log_std 用 clamp 限制范围，
    ``log_std_min`` 防止标准差塌陷为 0。``deterministic`` 推理直接取均值。
    """

    def __init__(
        self,
        features_dim,
        action_dim=4,
        hidden_dims=(256, 256),
        log_std_min=-5.0,
        log_std_max=2.0,
        init_log_std=-0.5,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.mean_mlp = MLP(features_dim, action_dim, hidden_dims=hidden_dims)
        # log_std 作为可学习参数（按动作维），比 MLP 输出更稳
        self.log_std = nn.Parameter(torch.full((action_dim,), init_log_std))

    def forward(self, z):
        mean = self.mean_mlp(z)
        log_std = self.log_std.clamp(self.log_std_min, self.log_std_max)
        log_std = log_std.expand_as(mean)
        return mean, log_std

    def sample(self, z, deterministic=False):
        mean, log_std = self.forward(z)
        if deterministic:
            return mean
        std = log_std.exp()
        return mean + std * torch.randn_like(mean)


def make_feature_encoder(
    obs_type="vision", features_dim=256, in_channels=3, state_dim=13
):
    """工厂：按观测类型构建特征提取器（视觉 CNN 或状态 MLP）。"""
    if obs_type == "vision":
        return NatureVisionEncoder(in_channels=in_channels, features_dim=features_dim)
    if obs_type == "state":
        return StateEncoder(state_dim=state_dim, features_dim=features_dim)
    raise ValueError("obs_type 只能是 'vision' 或 'state'，收到 %r" % obs_type)
