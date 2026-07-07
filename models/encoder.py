"""
Temporal Convolutional Network encoders for state and action histories.

Paper architecture (Section V-C):
- State encoder: TCN channels [8, 8, 16], input_dim=9, output latent_dim=24
- Action encoder: TCN channels [4, 4, 8], input_dim=4, output latent_dim=24

Both use Conv1d with kernel_size=3, zero-padding to preserve temporal dim,
followed by temporal mean pooling and a linear projection to latent_dim.
"""

import torch
import torch.nn as nn


class TCNEncoder(nn.Module):
    """
    TCN encoder for state history X_t = [x_{t-H}, ..., x_t].
    Maps H×9 state history → 24-dim latent vector.
    """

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
        # Conv1d expects (batch, channels, time)
        x = x.permute(0, 2, 1)
        x = self.conv_stack(x)
        # Global average pooling over time
        x = torch.mean(x, dim=2)
        # Project to latent
        z = self.fc(x)
        return z


class ActionEncoder(nn.Module):
    """
    TCN encoder for action history A_t = [a_{t-H}, ..., a_t].
    Maps H×4 action history → 24-dim latent vector.
    """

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
