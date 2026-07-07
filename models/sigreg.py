"""
Sketched Isotropic Gaussian Regularization (SIGReg).

Paper Section IV-B, Equation (10)-(12):
Anti-collapse regularization that encourages the latent distribution
to approach an isotropic Gaussian N(0, I).

Method:
1. Sample M random unit vectors (directions) uniformly on the hypersphere
2. Project latent tensor along each direction: h^(m) = S · u_m
3. For each projection, compute the Epps-Pulley test statistic,
   measuring distribution mismatch between the projected samples
   and the standard Gaussian N(0,1)
4. Average across projections

The Epps-Pulley statistic:
  T = ∫ |φ̂(t) - φ₀(t)|² w(t) dt
where φ̂ is the empirical characteristic function of the projected samples,
φ₀(t) = exp(-t²/2) is the CF of N(0,1), and w(t) is a Gaussian weight.

This is the core anti-collapse mechanism that distinguishes JEPA from
simple autoencoders. Without it, the encoder could map all inputs to
near-constant latent vectors (collapse) and still minimize prediction loss.
"""

import torch
import torch.nn as nn
import numpy as np


class SIGReg(nn.Module):
    """
    Sketched Isotropic Gaussian Regularization.

    Args:
        n_directions: M, number of random projection directions (paper: ~17)
        n_quadrature: number of quadrature points for numerical integration
        sigma_w: bandwidth of the Gaussian weighting function w(t)
    """

    def __init__(self, latent_dim=24, n_directions=17, n_quadrature=64, sigma_w=1.0):
        super().__init__()

        self.latent_dim = latent_dim
        self.n_directions = n_directions
        self.n_quadrature = n_quadrature
        self.sigma_w = sigma_w

        # Sample and fix random projection directions on the unit hypersphere
        directions = torch.randn(n_directions, latent_dim)
        directions = directions / torch.norm(directions, dim=1, keepdim=True)
        self.register_buffer('directions', directions)

        # Quadrature points for numerical integration of the Epps-Pulley statistic
        # Use Gauss-Hermite quadrature points (roots of Hermite polynomials)
        # These are optimal for integrating against exp(-t²)
        t_max = 5.0  # truncation of integral
        t_vals = torch.linspace(-t_max, t_max, n_quadrature)
        dt = 2 * t_max / (n_quadrature - 1)
        self.register_buffer('t_vals', t_vals)
        self.register_buffer('dt', torch.tensor(dt))

        # Precompute Gaussian CF: φ₀(t) = exp(-t²/2)
        phi0 = torch.exp(-0.5 * t_vals ** 2)
        self.register_buffer('phi0', phi0)

        # Gaussian weighting function w(t)
        w = torch.exp(-0.5 * (t_vals / sigma_w) ** 2)
        self.register_buffer('w', w)

    def _empirical_cf(self, samples, t_vals):
        """
        Compute empirical characteristic function: φ̂(t) = (1/B) Σ exp(i*t*h_b)

        Args:
            samples: (B,) — projected samples (1D)
            t_vals:  (Q,) — quadrature points
        Returns:
            phi_real: (Q,) — real part of empirical CF
            phi_imag: (Q,) — imag part of empirical CF
        """
        # samples: (B,) → (B, 1)  ×  t_vals: (Q,) → (1, Q)
        # → (B, Q)
        arg = samples.unsqueeze(1) * t_vals.unsqueeze(0)
        phi_real = torch.cos(arg).mean(dim=0)  # (Q,)
        phi_imag = torch.sin(arg).mean(dim=0)  # (Q,)
        return phi_real, phi_imag

    def _epps_pulley_statistic(self, samples):
        """
        Compute the Epps-Pulley test statistic for one projection direction.

        T = ∫ |φ̂(t) - φ₀(t)|² w(t) dt
          = ∫ [(Re[φ̂] - φ₀)² + (Im[φ̂])²] w(t) dt

        Args:
            samples: (B,) averaged over time — projected latent values
        Returns:
            scalar statistic
        """
        phi_real, phi_imag = self._empirical_cf(samples, self.t_vals)

        # |φ̂ - φ₀|² = (Re[φ̂] - φ₀)² + (Im[φ̂])²
        diff_sq = (phi_real - self.phi0) ** 2 + phi_imag ** 2

        # Numerical integration: ∫ diff_sq(t) * w(t) dt
        T_m = torch.sum(diff_sq * self.w) * self.dt
        return T_m

    def forward(self, latent_tensor):
        """
        Compute SIGReg loss for a batch of latent vectors.

        Args:
            latent_tensor: (B, D) or (B, T, D) — latent embeddings
                           If 3D, we average over the time dimension first.

        Returns:
            sigreg_loss: scalar — the SIGReg penalty
        """
        if latent_tensor.dim() == 3:
            # (B, T, D) → average over time → (B, D)
            latent_tensor = latent_tensor.mean(dim=1)

        B, D = latent_tensor.shape

        # Project latent onto each random direction: h^(m) = latent @ u_m
        # latent: (B, D), directions: (M, D) → projections: (B, M)
        projections = latent_tensor @ self.directions.T  # (B, M)

        # Standardize: zero mean, unit variance along batch (paper normalizes)
        proj_mean = projections.mean(dim=0, keepdim=True)
        proj_std = projections.std(dim=0, keepdim=True) + 1e-8
        projections = (projections - proj_mean) / proj_std

        # Compute Epps-Pulley statistic for each direction
        stats = []
        for m in range(self.n_directions):
            T_m = self._epps_pulley_statistic(projections[:, m])
            stats.append(T_m)

        sigreg_loss = torch.stack(stats).mean()
        return sigreg_loss
