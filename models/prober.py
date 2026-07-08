"""
Physics-Inspired Prober with Differentiable Kinematic Integration (DKI).

Paper Section IV-C.
"""

import numpy as np
import torch
import torch.nn as nn


class PhysicsProber(nn.Module):
    """Physics-inspired prober: latent -> residual accelerations."""

    def __init__(self, latent_dim=24, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 6),
        )

    def forward(self, z):
        residuals = self.network(z)
        # Residual acceleration bounds: ±2.0 m/s² / rad/s²
        residuals = torch.tanh(residuals) * 2.0
        delta_acc_trans = residuals[..., :3]
        delta_acc_rot = residuals[..., 3:6]
        return delta_acc_trans, delta_acc_rot


def skew_symmetric(v):
    *batch_dims, _ = v.shape
    zero = torch.zeros(*batch_dims, device=v.device)
    M = torch.stack([
        torch.stack([zero, -v[..., 2], v[..., 1]], dim=-1),
        torch.stack([v[..., 2], zero, -v[..., 0]], dim=-1),
        torch.stack([-v[..., 1], v[..., 0], zero], dim=-1),
    ], dim=-2)
    return M


def so3_exp(omega_dt):
    theta = torch.norm(omega_dt, dim=-1, keepdim=True)
    small = theta < 1e-8
    theta_safe = torch.where(small, torch.ones_like(theta), theta)
    u = omega_dt / theta_safe
    K = skew_symmetric(u)
    sin_theta = torch.sin(theta).unsqueeze(-1)
    cos_theta = torch.cos(theta).unsqueeze(-1)
    I = torch.eye(3, device=omega_dt.device).expand(*omega_dt.shape[:-1], 3, 3)
    R = I + sin_theta * K + (1.0 - cos_theta) * torch.matmul(K, K)
    I_expanded = I.clone()
    R = torch.where(small.unsqueeze(-1), I_expanded, R)
    return R


def compute_nominal_dynamics(state, motor_forces, params):
    mass = params['mass']
    J = params['J']
    l_arm = params['l']
    k_m = params['k_m']
    g = params['g']
    batch = state.shape[0]
    device = state.device

    euler = state[:, 6:9]
    roll, pitch, yaw = euler[:, 0], euler[:, 1], euler[:, 2]
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)

    R_mat = torch.zeros(batch, 3, 3, device=device)
    R_mat[:, 0, 0] = cp * cy
    R_mat[:, 0, 1] = sr * sp * cy - cr * sy
    R_mat[:, 0, 2] = cr * sp * cy + sr * sy
    R_mat[:, 1, 0] = cp * sy
    R_mat[:, 1, 1] = sr * sp * sy + cr * cy
    R_mat[:, 1, 2] = cr * sp * sy - sr * cy
    R_mat[:, 2, 0] = -sp
    R_mat[:, 2, 1] = sr * cp
    R_mat[:, 2, 2] = cr * cp

    total_thrust = motor_forces.sum(dim=1)
    thrust_body = torch.zeros(batch, 3, device=device)
    thrust_body[:, 2] = total_thrust
    thrust_world = torch.bmm(R_mat, thrust_body.unsqueeze(-1)).squeeze(-1)
    gravity_world = torch.tensor([0.0, 0.0, -g], device=device).expand(batch, -1)
    acc_trans_nominal = thrust_world / mass + gravity_world

    sqrt2 = np.sqrt(2.0)
    tau_x = l_arm / sqrt2 * (motor_forces[:, 0] - motor_forces[:, 1]
                              - motor_forces[:, 2] + motor_forces[:, 3])
    tau_y = l_arm / sqrt2 * (motor_forces[:, 0] + motor_forces[:, 1]
                              - motor_forces[:, 2] - motor_forces[:, 3])
    tau_z = k_m * (motor_forces[:, 0] - motor_forces[:, 1]
                   + motor_forces[:, 2] - motor_forces[:, 3])
    tau = torch.stack([tau_x, tau_y, tau_z], dim=1)

    J_tensor = torch.tensor(J, dtype=torch.float32, device=device)
    J_inv = torch.inverse(J_tensor).unsqueeze(0).expand(batch, -1, -1)
    acc_rot_nominal = torch.bmm(J_inv, tau.unsqueeze(-1)).squeeze(-1)

    return acc_trans_nominal, acc_rot_nominal, R_mat


def dki_integrate(x0, motor_forces_seq, delta_acc_trans, delta_acc_rot, params, dt=0.05):
    batch, T = motor_forces_seq.shape[:2]
    device = x0.device

    pos = x0[:, :3].clone()
    vel = x0[:, 3:6].clone()
    euler = x0[:, 6:9].clone()
    omega = torch.zeros(batch, 3, device=device)

    state_list = []

    for k in range(T):
        current_state = torch.cat([pos, vel, euler], dim=-1)
        acc_nom_trans, acc_nom_rot, R_mat = compute_nominal_dynamics(
            current_state, motor_forces_seq[:, k, :], params)

        acc_trans = acc_nom_trans + delta_acc_trans[:, k, :]
        acc_rot = acc_nom_rot + delta_acc_rot[:, k, :]

        vel = vel + acc_trans * dt
        vel = torch.clamp(vel, -30.0, 30.0)
        pos = pos + vel * dt
        omega = omega + acc_rot * dt
        omega = torch.clamp(omega, -20.0, 20.0)

        omega_dt = omega * dt
        dR = so3_exp(omega_dt)
        R_new = torch.bmm(R_mat, dR)

        roll_new = torch.atan2(R_new[:, 2, 1], R_new[:, 2, 2])
        pitch_new = -torch.asin(torch.clamp(R_new[:, 2, 0], -1.0, 1.0))
        yaw_new = torch.atan2(R_new[:, 1, 0], R_new[:, 0, 0])
        euler = torch.stack([roll_new, pitch_new, yaw_new], dim=-1)

        state_k = torch.cat([pos.clone(), vel.clone(), euler.clone()], dim=-1)
        state_list.append(state_k)

    states = torch.stack(state_list, dim=1)

    # NaN safety: replace NaN with zero (will produce large loss → optimizer avoids)
    if torch.isnan(states).any():
        states = torch.nan_to_num(states, nan=0.0, posinf=100.0, neginf=-100.0)

    return states


class SimpleProber(nn.Module):
    """Simple MLP prober: latent -> state (baseline)."""

    def __init__(self, latent_dim=24, hidden_dim=64, state_dim=9):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )

    def forward(self, z):
        return self.network(z)
