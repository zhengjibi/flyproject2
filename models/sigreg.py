"""
Sketched Isotropic Gaussian Regularization (SIGReg)：抗坍缩正则，迫使潜空间分布趋近各向同性高斯 N(0,I)。
"""

import torch
import torch.nn as nn
import numpy as np


class SIGReg(nn.Module):
    """SIGReg：通过随机投影 + Epps-Pulley 检验统计量测量潜分布与 N(0,I) 的偏差。"""

    def __init__(self, latent_dim=24, n_directions=17, n_quadrature=64, sigma_w=1.0):
        super().__init__()

        self.latent_dim = latent_dim
        self.n_directions = n_directions
        self.n_quadrature = n_quadrature
        self.sigma_w = sigma_w

        # 采样并固定单位超球面上的随机投影方向
        directions = torch.randn(n_directions, latent_dim)
        directions = directions / torch.norm(directions, dim=1, keepdim=True)
        self.register_buffer('directions', directions)

        # Epps-Pulley 统计量的数值积分节点
        t_max = 5.0
        t_vals = torch.linspace(-t_max, t_max, n_quadrature)
        dt = 2 * t_max / (n_quadrature - 1)
        self.register_buffer('t_vals', t_vals)
        self.register_buffer('dt', torch.tensor(dt))

        # 标准正态特征函数 φ₀(t) = exp(-t²/2)
        phi0 = torch.exp(-0.5 * t_vals ** 2)
        self.register_buffer('phi0', phi0)

        # 高斯权重函数 w(t)
        w = torch.exp(-0.5 * (t_vals / sigma_w) ** 2)
        self.register_buffer('w', w)

    def _empirical_cf(self, samples, t_vals):
        """经验特征函数：φ̂(t) = (1/B) Σ exp(i*t*h_b)。"""
        arg = samples.unsqueeze(1) * t_vals.unsqueeze(0)
        phi_real = torch.cos(arg).mean(dim=0)
        phi_imag = torch.sin(arg).mean(dim=0)
        return phi_real, phi_imag

    def _epps_pulley_statistic(self, samples):
        """Epps-Pulley 检验统计量：T = ∫ |φ̂(t) - φ₀(t)|² w(t) dt。"""
        phi_real, phi_imag = self._empirical_cf(samples, self.t_vals)

        diff_sq = (phi_real - self.phi0) ** 2 + phi_imag ** 2

        T_m = torch.sum(diff_sq * self.w) * self.dt
        return T_m

    def forward(self, latent_tensor):
        """
        latent_tensor: (B, D) 或 (B, T, D)。三维时先对时间维度求均值。
        返回 sigreg_loss 标量。
        """
        if latent_tensor.dim() == 3:
            latent_tensor = latent_tensor.mean(dim=1)

        B, D = latent_tensor.shape

        # 投影到随机方向：h^(m) = latent @ u_m
        projections = latent_tensor @ self.directions.T

        # 沿 batch 维度标准化
        proj_mean = projections.mean(dim=0, keepdim=True)
        proj_std = projections.std(dim=0, keepdim=True) + 1e-8
        projections = (projections - proj_mean) / proj_std

        # 对每个投影方向计算 Epps-Pulley 统计量
        stats = []
        for m in range(self.n_directions):
            T_m = self._epps_pulley_statistic(projections[:, m])
            stats.append(T_m)

        sigreg_loss = torch.stack(stats).mean()
        return sigreg_loss
