"""
TCN 编码器：对状态和动作历史进行时序卷积编码，输出固定维度潜变量。
"""

import torch
import torch.nn as nn


class TCNEncoder(nn.Module):
    """TCN 状态编码器：H×state_dim → latent_dim。"""

    def __init__(self, input_dim=9, channels=(8, 8, 16), latent_dim=24, kernel_size=3):
        super().__init__()

        layers = []
        in_ch = input_dim
        for out_ch in channels:
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size,
                          padding=kernel_size // 2),
                nn.ReLU(),
            ])
            in_ch = out_ch

        self.conv_stack = nn.Sequential(*layers)
        self.fc = nn.Linear(channels[-1], latent_dim)

    def forward(self, x):
        # x: (batch, history_len, input_dim)
        # Conv1d 要求 (batch, channels, time)
        x = x.permute(0, 2, 1)
        x = self.conv_stack(x)
        # 时间维度全局平均池化
        x = torch.mean(x, dim=2)
        z = self.fc(x)
        return z


class ActionEncoder(nn.Module):
    """TCN 动作编码器：H×action_dim → latent_dim。"""

    def __init__(self, input_dim=4, channels=(4, 4, 8), latent_dim=24, kernel_size=3):
        super().__init__()

        layers = []
        in_ch = input_dim
        for out_ch in channels:
            layers.extend([
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size,
                          padding=kernel_size // 2),
                nn.ReLU(),
            ])
            in_ch = out_ch

        self.conv_stack = nn.Sequential(*layers)
        self.fc = nn.Linear(channels[-1], latent_dim)

    def forward(self, a):
        # a: (batch, history_len, action_dim)
        a = a.permute(0, 2, 1)
        a = self.conv_stack(a)
        a = torch.mean(a, dim=2)
        z = self.fc(a)
        return z
