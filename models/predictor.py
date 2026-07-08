"""
递归自回归潜变量动力学预测器：单层 GRU，将上一步输出作为下一步输入，展开 T 步。
"""

import torch
import torch.nn as nn


class GRUPredictor(nn.Module):
    """带动作条件化的递归自回归预测器。"""

    def __init__(self, latent_dim=24, hidden_dim=48):
        super().__init__()

        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.input_norm = nn.LayerNorm(latent_dim * 2)

        self.gru_cell = nn.GRUCell(
            input_size=latent_dim * 2,
            hidden_size=hidden_dim,
        )
        self.output_layer = nn.Linear(hidden_dim, latent_dim)
        self.output_norm = nn.LayerNorm(latent_dim)

    def forward(self, s_t, z_seq):
        """
        s_t:   (batch, latent_dim)      初始状态潜变量
        z_seq: (batch, T, latent_dim)   每步动作潜变量
        返回  s_pred: (batch, T, latent_dim)
        """
        batch_size, T, _ = z_seq.shape
        device = z_seq.device

        h = torch.zeros(batch_size, self.hidden_dim, device=device)

        s_current = s_t
        predictions = []

        for k in range(T):
            # 拼接状态和动作潜变量，归一化以保证稳定性
            gru_input = torch.cat([s_current, z_seq[:, k, :]], dim=-1)
            gru_input = self.input_norm(gru_input)

            h = self.gru_cell(gru_input, h)

            s_next = self.output_layer(h)
            s_next = self.output_norm(s_next)

            predictions.append(s_next)

            # 自回归：将预测反馈为下一步的状态输入
            s_current = s_next

        s_pred = torch.stack(predictions, dim=1)
        return s_pred
