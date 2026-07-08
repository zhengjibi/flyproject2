"""
MPPI Closed-Loop Tracking Demo.

Uses the trained SkyJEPA world model inside MPPI to track a circular
reference trajectory. Compares:
1. Open-loop prediction (model rollout without feedback)
2. MPPI closed-loop control (re-plan at each step using learned model)
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA
from controllers import MPPIController

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load model
state_mean = np.load("data/state_mean.npy")
state_std = np.load("data/state_std.npy")

model = SkyJEPA(use_physics_prober=False, predictor_hidden_dim=64, prober_hidden_dim=128).to(device)
model.load_state_dict(torch.load("skyjepa_model.pth", map_location=device, weights_only=True))
model.eval()
print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} params")

# Load a test trajectory as ground truth
dataset = QuadrotorDataset("data/test_trajectory.npy")
state_full, action_full, future_state = dataset[0]  # pick first test trajectory

H = 10
T = 20

# ---- 1. Open-loop prediction ----
print("\n[1/3] Open-loop prediction...")
sf_norm = (state_full.unsqueeze(0).to(device) - torch.tensor(state_mean, device=device)) / torch.tensor(state_std, device=device)
af_norm = action_full.unsqueeze(0).to(device) / 10.0

with torch.no_grad():
    pred_norm = model(sf_norm, af_norm)
    pred_open = pred_norm[0].cpu() * torch.tensor(state_std) + torch.tensor(state_mean)

true_future = future_state.numpy()

# ---- 2. MPPI closed-loop tracking ----
print("[2/3] MPPI closed-loop tracking (this may take a minute)...")

controller = MPPIController(
    model,
    state_mean=state_mean,
    state_std=state_std,
    horizon=T,
    num_samples=100,   # K=100 action samples per step
    temperature=0.5,
    noise_std=0.3,
    device=device,
)

# Initialize with history
state_hist = state_full[:H].unsqueeze(0).numpy()   # (1, H, 9)
action_hist = action_full[:H].unsqueeze(0).numpy()  # (1, H, 4)
ref_traj = true_future[:T].reshape(1, T, 9)         # (1, T, 9)

# Run MPPI for each step (simulated closed-loop)
tracked_states = []
current_state = state_full[H-1:H].numpy().copy()  # start from last history state

for step in range(T):
    # Reference from this step onward
    remaining = T - step
    ref = ref_traj[:, :remaining, :]

    # Get optimal action from MPPI
    opt_action, info = controller.control(
        torch.tensor(state_hist, device=device),
        torch.tensor(action_hist, device=device),
        torch.tensor(ref, device=device),
    )

    # Simulate: use nominal dynamics (dki_integrate with zero residuals)
    # to forward-simulate the effect of MPPI actions on the quadrotor
    opt_action_np = opt_action.cpu().numpy().reshape(1, 1, 4)
    from models.prober import dki_integrate

    current_state_t = torch.tensor(state_hist[:, -1, :9], device=device).float()
    action_1step = torch.tensor(opt_action_np, device=device).float()
    delta_zero = torch.zeros(1, 1, 3, device=device)

    params = {'mass':1.3, 'J':np.diag([0.02,0.02,0.03]), 'l':0.2, 'k_m':0.05, 'g':9.81}
    next_phys = dki_integrate(current_state_t, action_1step, delta_zero, delta_zero, params, dt=0.05)
    next_state = next_phys[0, 0].cpu().numpy()
    tracked_states.append(next_state)

    # Slide history window: drop oldest, append new
    state_hist = np.concatenate([
        state_hist[:, 1:, :],
        next_state.reshape(1, 1, 9),
    ], axis=1)

    action_hist = np.concatenate([
        action_hist[:, 1:, :],
        opt_action_np,
    ], axis=1)

    if (step + 1) % 5 == 0:
        print(f"  Step {step+1}/{T} | Cost: {info['min_cost']:.1f} | "
              f"Action: [{opt_action_np[0,0,0]:.2f}, {opt_action_np[0,0,1]:.2f}, "
              f"{opt_action_np[0,0,2]:.2f}, {opt_action_np[0,0,3]:.2f}]")

tracked = np.stack(tracked_states, axis=0)  # (T, 9)

# ---- 3. Plot ----
print("[3/3] Plotting results...")

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# 3D trajectory
ax = axes[0, 0]
ax = fig.add_subplot(2, 2, 1, projection='3d')
past = state_full[:H, :3].numpy()
ax.plot(past[:, 0], past[:, 1], past[:, 2], 'o-', linewidth=2, markersize=3,
        label='History', color='gray', alpha=0.6)
ax.plot(true_future[:, 0], true_future[:, 1], true_future[:, 2],
        '-', linewidth=2.5, label='Ground Truth', color='blue')
ax.plot(pred_open[:, 0], pred_open[:, 1], pred_open[:, 2],
        '--', linewidth=2, label='Open-Loop Pred', color='red', alpha=0.7)
ax.plot(tracked[:, 0], tracked[:, 1], tracked[:, 2],
        's-', linewidth=2, markersize=4, label='MPPI Tracked', color='green')
ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
ax.set_title('3D Trajectory: Open-Loop vs MPPI Closed-Loop')
ax.legend(fontsize=8)

# Position error over time
ax = axes[0, 1]
steps = np.arange(1, T+1)
open_pos_err = np.linalg.norm(pred_open[:, :3] - true_future[:, :3], axis=1)
mppi_pos_err = np.linalg.norm(tracked[:, :3] - true_future[:, :3], axis=1)
ax.plot(steps, open_pos_err, 'o-', markersize=3, label='Open-Loop', color='red')
ax.plot(steps, mppi_pos_err, 's-', markersize=3, label='MPPI Closed-Loop', color='green')
ax.set_xlabel('Step'); ax.set_ylabel('Position Error [m]')
ax.set_title('Position Tracking Error')
ax.legend(); ax.grid(True, alpha=0.3)

# Z (altitude) tracking
ax = axes[1, 0]
ax.plot(steps, true_future[:, 2], '-', linewidth=2, label='Ground Truth', color='blue')
ax.plot(steps, pred_open[:, 2], '--', linewidth=2, label='Open-Loop', color='red')
ax.plot(steps, tracked[:, 2], 's-', linewidth=1.5, markersize=3, label='MPPI', color='green')
ax.set_xlabel('Step'); ax.set_ylabel('Z [m]')
ax.set_title('Altitude Tracking')
ax.legend(); ax.grid(True, alpha=0.3)

# XY tracking
ax = axes[1, 1]
ax.plot(true_future[:, 0], true_future[:, 1], '-', linewidth=2, label='Ground Truth', color='blue')
ax.plot(pred_open[:, 0], pred_open[:, 1], '--', linewidth=2, label='Open-Loop', color='red')
ax.plot(tracked[:, 0], tracked[:, 1], 's-', linewidth=1.5, markersize=3, label='MPPI', color='green')
ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
ax.set_title('XY Position Tracking')
ax.legend(); ax.grid(True, alpha=0.3); ax.axis('equal')

plt.suptitle('SkyJEPA + MPPI: Closed-Loop Model Predictive Control\n'
             f'(Open-Loop mean error: {open_pos_err.mean():.2f}m | '
             f'MPPI mean error: {mppi_pos_err.mean():.2f}m)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("MPPI_tracking_demo.png", dpi=200, bbox_inches='tight')
print(f"\nSaved: MPPI_tracking_demo.png")
print(f"Open-Loop mean position error: {open_pos_err.mean():.2f} m")
print(f"MPPI Closed-Loop mean position error: {mppi_pos_err.mean():.2f} m")
print(f"Improvement: {(1 - mppi_pos_err.mean()/open_pos_err.mean())*100:.1f}%")
plt.close()
