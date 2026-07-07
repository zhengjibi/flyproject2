"""
Comprehensive evaluation for SkyJEPA with normalization support.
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
model = SkyJEPA(use_physics_prober=False).to(device)
model.load_state_dict(torch.load("skyjepa_model.pth", map_location=device,
                                  weights_only=True))
model.eval()

# Evaluate
position_errors = []
velocity_errors = []
attitude_errors = []

with torch.no_grad():
    for state_full, action_full, future_state in test_loader:
        state_full = state_full.to(device)
        action_full = action_full.to(device)
        future_state = future_state.to(device)

        # Normalize input
        sf_norm = (state_full - state_mean_t.to(device)) / state_std_t.to(device)
        af_norm = action_full / 10.0

        # Predict
        pred_norm = model(sf_norm, af_norm)  # (batch, T, 9)

        # Denormalize prediction
        pred = pred_norm * state_std_t.to(device) + state_mean_t.to(device)

        # Position error (m) — in raw space
        pos_err = torch.norm(pred[:, :, :3] - future_state[:, :, :3], dim=2)
        position_errors.append(pos_err.cpu())

        vel_err = torch.norm(pred[:, :, 3:6] - future_state[:, :, 3:6], dim=2)
        velocity_errors.append(vel_err.cpu())

        att_err = torch.norm(pred[:, :, 6:9] - future_state[:, :, 6:9], dim=2)
        att_err_deg = att_err * (180.0 / np.pi)
        attitude_errors.append(att_err_deg.cpu())

position_errors = torch.cat(position_errors, dim=0)
velocity_errors = torch.cat(velocity_errors, dim=0)
attitude_errors = torch.cat(attitude_errors, dim=0)

pos_curve = position_errors.mean(dim=0)
vel_curve = velocity_errors.mean(dim=0)
att_curve = attitude_errors.mean(dim=0)

pos_mean = position_errors.mean().item()
pos_var = position_errors.var().item()
att_mean = attitude_errors.mean().item()
att_var = attitude_errors.var().item()

# Error rate
per_step = position_errors.mean(dim=0)
error_growth = per_step[1:] - per_step[:-1]
mean_error_rate = error_growth.mean().item()

print("\n" + "=" * 60)
print("SkyJEPA Evaluation Results")
print("=" * 60)

print(f"\n{'Metric':<30} {'Mean':>10} {'Variance':>10}")
print("-" * 50)
print(f"{'Position RMSE [m]':<30} {pos_mean:>10.4f} {pos_var:>10.4f}")
print(f"{'Attitude Error [deg]':<30} {att_mean:>10.4f} {att_var:>10.4f}")
print(f"{'Mean Position Error Rate':<30} {mean_error_rate:>10.6f}")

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
