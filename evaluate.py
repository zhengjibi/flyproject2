"""
Comprehensive evaluation for SkyJEPA with normalization support.

Evaluates:
- Position / Velocity / Attitude RMSE per prediction step
- Compounding Ratio (CR): measures error accumulation over horizon
- Temporal Straightening: measures latent trajectory smoothness
"""

import torch
import numpy as np
from torch.utils.data import DataLoader

from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load normalization stats
state_mean = np.load("data/state_mean.npy")
state_std = np.load("data/state_std.npy")
state_mean_t = torch.tensor(state_mean, dtype=torch.float32)
state_std_t = torch.tensor(state_std, dtype=torch.float32)

# Load data
test_dataset = QuadrotorDataset("data/test_trajectory.npy")
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
print(f"Test samples: {len(test_dataset)}")

# Load model
model = SkyJEPA(use_physics_prober=False, predictor_hidden_dim=64, prober_hidden_dim=128).to(device)
model.load_state_dict(torch.load("skyjepa_model.pth", map_location=device,
                                  weights_only=True))
model.eval()

# Evaluate
position_errors = []
velocity_errors = []
attitude_errors = []
latent_predictions = []
latent_targets = []

with torch.no_grad():
    for state_full, action_full, future_state in test_loader:
        state_full = state_full.to(device)
        action_full = action_full.to(device)
        future_state = future_state.to(device)

        # Normalize input
        sf_norm = (state_full - state_mean_t.to(device)) / state_std_t.to(device)
        af_norm = action_full / 10.0

        # Get latent predictions for metrics
        s_pred, s_target, _ = model.forward_latent(sf_norm, af_norm)
        latent_predictions.append(s_pred.cpu())
        latent_targets.append(s_target.cpu())

        # Predict
        pred_norm = model(sf_norm, af_norm)  # (batch, T, 9)

        # Denormalize prediction
        pred = pred_norm * state_std_t.to(device) + state_mean_t.to(device)

        # Position error (m) — in raw space
        pos_err = torch.norm(pred[:, :, :3] - future_state[:, :, :3], dim=2)
        position_errors.append(pos_err.cpu())

        vel_err = torch.norm(pred[:, :, 3:6] - future_state[:, :, 3:6], dim=2)
        velocity_errors.append(vel_err.cpu())

        # Proper circular angle difference (handles ±π wrapping)
        att_diff = pred[:, :, 6:9] - future_state[:, :, 6:9]
        att_diff = torch.atan2(torch.sin(att_diff), torch.cos(att_diff))  # wrap to [-π, π]
        att_err = torch.norm(att_diff, dim=2)  # combined roll/pitch/yaw error in rad
        att_err_deg = att_err * (180.0 / np.pi)
        attitude_errors.append(att_err_deg.cpu())

position_errors = torch.cat(position_errors, dim=0)
velocity_errors = torch.cat(velocity_errors, dim=0)
attitude_errors = torch.cat(attitude_errors, dim=0)
s_pred_all = torch.cat(latent_predictions, dim=0)   # (N, T, latent_dim)
s_target_all = torch.cat(latent_targets, dim=0)     # (N, T, latent_dim)

pos_curve = position_errors.mean(dim=0)
vel_curve = velocity_errors.mean(dim=0)
att_curve = attitude_errors.mean(dim=0)

pos_mean = position_errors.mean().item()
pos_var = position_errors.var().item()
att_mean = attitude_errors.mean().item()
att_var = attitude_errors.var().item()

# ============================
# 1. Error Rate (ER_k)
# ============================
per_step = position_errors.mean(dim=0)
error_growth = per_step[1:] - per_step[:-1]
mean_error_rate = error_growth.mean().item()

# ============================
# 2. Compounding Ratio (CR)
# CR = (E_T - E_1) / ((T-1) * E_1)
# CR > 0 → error compounds; CR ≈ 0 → error doesn't compound
# ============================
T = per_step.shape[0]
E_1 = per_step[0].item()
E_T = per_step[-1].item()
if E_1 > 1e-6:
    CR = (E_T - E_1) / ((T - 1) * E_1)
else:
    CR = 0.0
print(f"\nCompounding Ratio (CR): {CR:.6f}")
print(f"  (CR ≈ 0 means no error compounding; CR > 0 means accumulation)")

# ============================
# 3. Temporal Straightening
# Measures smoothness of latent trajectories via second-order differences.
# Lower = smoother (more "straight" in latent space).
# ============================
# Compute ||s_{k+1} - 2*s_k + s_{k-1}||² for each trajectory
latent_diffs_2 = s_pred_all[:, 2:, :] - 2 * s_pred_all[:, 1:-1, :] + s_pred_all[:, :-2, :]
temporal_straightening = latent_diffs_2.pow(2).sum(dim=-1).sqrt().mean().item()

print(f"\nTemporal Straightening: {temporal_straightening:.6f}")
print(f"  (Lower = smoother latent trajectories)")

# ============================
# 4. Latent prediction consistency
# ============================
latent_mse = torch.mean((s_pred_all - s_target_all) ** 2).item()
print(f"\nLatent Prediction MSE: {latent_mse:.6f}")

# ============================
# Print Results
# ============================

print("\n" + "=" * 60)
print("SkyJEPA Evaluation Results")
print("=" * 60)

print(f"\n{'Metric':<30} {'Mean':>10} {'Variance':>10}")
print("-" * 50)
print(f"{'Position RMSE [m]':<30} {pos_mean:>10.4f} {pos_var:>10.4f}")
print(f"{'Attitude Error [deg]':<30} {att_mean:>10.4f} {att_var:>10.4f}")
print(f"{'Mean Position Error Rate':<30} {mean_error_rate:>10.6f}")
print(f"{'Compounding Ratio (CR)':<30} {CR:>10.6f}")
print(f"{'Temporal Straightening':<30} {temporal_straightening:>10.6f}")
print(f"{'Latent Prediction MSE':<30} {latent_mse:>10.6f}")

print(f"\n{'Horizon':<10} {'Pos[m]':>8} {'Vel[m/s]':>8} {'Att[deg]':>8}")
print("-" * 42)
for k in [0, 4, 9, 14, 19]:
    print(f"{k+1:<10} {pos_curve[k]:>8.4f} {vel_curve[k]:>8.4f} "
          f"{att_curve[k]:>8.4f}")

print(f"\nFinal horizon (T=20) errors:")
print(f"  Position:  {pos_curve[-1]:.4f} m")
print(f"  Velocity:  {vel_curve[-1]:.4f} m/s")
print(f"  Attitude:  {att_curve[-1]:.4f} deg")

np.save("eval_position_error.npy", pos_curve.numpy())
np.save("eval_velocity_error.npy", vel_curve.numpy())
np.save("eval_attitude_error.npy", att_curve.numpy())
np.save("eval_error_growth.npy", error_growth.numpy())
print("\nError curves saved.")
