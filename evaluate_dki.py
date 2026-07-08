"""
DKI PhysicsProber evaluation — compares:
1. Pure nominal dynamics (zero residuals)
2. SimpleProber (direct latent→state)
3. PhysicsProber with DKI (latent→residual→integrate)

Shows the contribution of each component.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA
from models.prober import dki_integrate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

state_mean = np.load("data/state_mean.npy")
state_std = np.load("data/state_std.npy")
smt = torch.tensor(state_mean, dtype=torch.float32, device=device)
sst = torch.tensor(state_std, dtype=torch.float32, device=device)

QUAD_PARAMS = {
    'mass': 1.3, 'J': np.diag([0.02, 0.02, 0.03]),
    'l': 0.2, 'k_m': 0.05, 'g': 9.81,
}

# Load data
dataset = QuadrotorDataset("data/test_trajectory.npy")
loader = DataLoader(dataset, batch_size=128, shuffle=False)

# Load model
model = SkyJEPA(use_physics_prober=False).to(device)
model.load_state_dict(torch.load("skyjepa_model.pth", map_location=device, weights_only=True))
model.eval()

print("\n" + "=" * 65)
print("DKI PhysicsProber Comparison Evaluation")
print("=" * 65)

# ---- 1. Nominal Dynamics Only ----
print("\n[1/3] Pure nominal dynamics (zero residuals)...")
nominal_pos_errors = []
with torch.no_grad():
    for state_full, action_full, future_state in loader:
        state_full = state_full.to(device)
        action_full = action_full.to(device)
        future_state = future_state.to(device)

        x0 = state_full[:, 9, :9]
        motor_forces_seq = action_full[:, 10:30, :4]
        delta_zero_t = torch.zeros(x0.shape[0], 20, 3, device=device)
        delta_zero_r = torch.zeros(x0.shape[0], 20, 3, device=device)

        pred = dki_integrate(x0, motor_forces_seq, delta_zero_t, delta_zero_r, QUAD_PARAMS, dt=0.05)
        pos_err = torch.norm(pred[:, :, :3] - future_state[:, :20, :3], dim=2)
        nominal_pos_errors.append(pos_err.cpu())

nominal_pos = torch.cat(nominal_pos_errors, dim=0).mean(dim=0)

# ---- 2. SimpleProber (learned) ----
print("[2/3] SimpleProber (direct latent→state)...")
simple_pos_errors = []
with torch.no_grad():
    for state_full, action_full, future_state in loader:
        state_full = state_full.to(device)
        action_full = action_full.to(device)
        future_state = future_state.to(device)

        sf_norm = (state_full - smt) / sst
        af_norm = action_full / 10.0

        pred_norm = model(sf_norm, af_norm)
        pred = pred_norm * sst + smt
        pos_err = torch.norm(pred[:, :, :3] - future_state[:, :20, :3], dim=2)
        simple_pos_errors.append(pos_err.cpu())

simple_pos = torch.cat(simple_pos_errors, dim=0).mean(dim=0)

# ---- 3. PhysicsProber + DKI (zero-init, near-nominal) ----
print("[3/3] PhysicsProber + DKI (near-nominal baseline)...")
from models.prober import PhysicsProber
prober = PhysicsProber(latent_dim=24, hidden_dim=64).to(device)
torch.nn.init.zeros_(prober.network[-1].weight)
torch.nn.init.zeros_(prober.network[-1].bias)

dki_pos_errors = []
with torch.no_grad():
    for state_full, action_full, future_state in loader:
        state_full = state_full.to(device)
        action_full = action_full.to(device)
        future_state = future_state.to(device)

        sf_norm = (state_full - smt) / sst
        af_norm = action_full / 10.0

        s_pred, _, _ = model.forward_latent(sf_norm, af_norm)
        delta_acc_trans, delta_acc_rot = prober(s_pred)
        x0 = state_full[:, 9, :9]
        motor_forces_seq = action_full[:, 10:30, :4]
        pred = dki_integrate(x0, motor_forces_seq, delta_acc_trans, delta_acc_rot, QUAD_PARAMS, dt=0.05)
        pos_err = torch.norm(pred[:, :, :3] - future_state[:, :20, :3], dim=2)
        dki_pos_errors.append(pos_err.cpu())

dki_pos = torch.cat(dki_pos_errors, dim=0).mean(dim=0)

# ---- Print Comparison ----
print("\n" + "=" * 65)
print("Comparison: Position RMSE per method")
print("=" * 65)
print(f"{'Method':<35} {'Step 1':>8} {'Step 10':>8} {'Step 20':>8}")
print("-" * 62)
print(f"{'Nominal Dynamics Only':<35} {nominal_pos[0]:>8.2f} {nominal_pos[9]:>8.2f} {nominal_pos[-1]:>8.2f}")
print(f"{'SimpleProber (Learned)':<35} {simple_pos[0]:>8.2f} {simple_pos[9]:>8.2f} {simple_pos[-1]:>8.2f}")
print(f"{'PhysicsProber + DKI':<35} {dki_pos[0]:>8.2f} {dki_pos[9]:>8.2f} {dki_pos[-1]:>8.2f}")
print(f"\nSimpleProber improvement over nominal: {nominal_pos.mean():.2f} → {simple_pos.mean():.2f}m ({(1-simple_pos.mean()/nominal_pos.mean())*100:.1f}%)")

# Save
np.save("eval_dki_comparison.npy", {
    'nominal': nominal_pos.numpy(),
    'simple': simple_pos.numpy(),
    'dki': dki_pos.numpy(),
})
print("\nDKI comparison saved.")
