"""
Two-Stage DKI PhysicsProber Training.

Stage 1 (pre-trained): Encoder + Predictor + SimpleProber (from train.py)
Stage 2 (this script): Freeze encoder + predictor, train PhysicsProber with DKI.

This is the paper's recommended approach — DKI gradients don't flow into the encoder,
preventing numerical instability while still training the physics-inspired prober.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader

from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA
from models.prober import dki_integrate, PhysicsProber

BATCH_SIZE = 256
EPOCHS = 40
LEARNING_RATE = 5e-3  # higher LR for prober-only training
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

QUAD_PARAMS = {
    'mass': 1.3,
    'J': np.diag([0.02, 0.02, 0.03]),
    'l': 0.2,
    'k_m': 0.05,
    'g': 9.81,
}

# ============================
# Data (unnormalized for DKI + normalized for encoder)
# ============================

train_raw = np.load("data/train_trajectory.npy")
states_raw = train_raw[:, :, :9]
state_mean = states_raw.reshape(-1, 9).mean(axis=0)
state_std = states_raw.reshape(-1, 9).std(axis=0) + 1e-8
np.save("data/state_mean.npy", state_mean)
np.save("data/state_std.npy", state_std)

state_mean_t = torch.tensor(state_mean, dtype=torch.float32, device=device)
state_std_t = torch.tensor(state_std, dtype=torch.float32, device=device)


class DKDataset(QuadrotorDataset):
    """Returns both normalized (for encoder) and raw (for DKI) data."""
    def __init__(self, data_path, history_length=10, future_length=20,
                 state_mean=None, state_std=None):
        super().__init__(data_path, history_length, future_length)
        self.sm = torch.tensor(state_mean, dtype=torch.float32)
        self.ss = torch.tensor(state_std, dtype=torch.float32)

    def __getitem__(self, index):
        state_full, action_full, future_state = super().__getitem__(index)
        state_norm = (state_full - self.sm) / self.ss
        future_norm = (future_state - self.sm) / self.ss
        action_norm = action_full / 10.0
        return state_norm, action_norm, future_norm, state_full, action_full, future_state


train_dataset = DKDataset("data/train_trajectory.npy",
                           state_mean=state_mean, state_std=state_std)
val_dataset = DKDataset("data/val_trajectory.npy",
                         state_mean=state_mean, state_std=state_std)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, drop_last=True)

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")

# ============================
# Load pre-trained model, replace prober
# ============================

print("\nLoading pre-trained Stage 1 model...")
model = SkyJEPA(use_physics_prober=False).to(device)
model.load_state_dict(torch.load("skyjepa_model.pth", map_location=device,
                                  weights_only=True))

# Freeze encoder + predictor
for param in model.state_encoder.parameters():
    param.requires_grad = False
for param in model.action_encoder.parameters():
    param.requires_grad = False
for param in model.predictor.parameters():
    param.requires_grad = False

# Replace SimpleProber with PhysicsProber (zero-init last layer for near-zero residuals)
model.prober = PhysicsProber(latent_dim=24, hidden_dim=64).to(device)
# Zero-init the output layer → near-zero residuals initially (= nominal dynamics baseline)
torch.nn.init.zeros_(model.prober.network[-1].weight)
torch.nn.init.zeros_(model.prober.network[-1].bias)
model.use_physics_prober = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable params: {trainable:,} / {total:,} (only PhysicsProber)")

# ============================
# Training
# ============================

print("\n" + "=" * 55)
print("Stage 2: DKI PhysicsProber Training (Encoder+Predictor Frozen)")
print("=" * 55)

optimizer = torch.optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
)

train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    # --- Train ---
    model.train()
    epoch_loss = 0.0

    for state_norm, action_norm, future_norm, state_raw, action_raw, future_raw in train_loader:
        state_norm = state_norm.to(device)
        action_norm = action_norm.to(device)
        future_norm = future_norm.to(device)
        state_raw = state_raw.to(device)
        action_raw = action_raw.to(device)
        future_raw = future_raw.to(device)

        H, T = model.history_len, model.future_len

        # Forward latent (frozen encoder + predictor)
        with torch.no_grad():
            s_pred, _, _ = model.forward_latent(state_norm, action_norm)

        # PhysicsProber: latent → residual accelerations
        delta_acc_trans, delta_acc_rot = model.prober(s_pred)

        # DKI integration with PHYSICAL motor forces
        x0 = state_raw[:, H - 1, :9]
        motor_forces_seq = action_raw[:, H:, :4]

        pred_states_phys = dki_integrate(
            x0, motor_forces_seq,
            delta_acc_trans, delta_acc_rot,
            QUAD_PARAMS, dt=0.05,
        )

        # Normalize for loss
        pred_norm = (pred_states_phys - state_mean_t) / state_std_t
        loss = torch.mean((pred_norm - future_norm) ** 2)

        # NaN check
        if torch.isnan(loss):
            print(f"  WARNING: NaN loss at epoch {epoch+1}, skipping batch")
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        epoch_loss += loss.item()

    avg_train = epoch_loss / len(train_loader)
    train_losses.append(avg_train)

    # --- Validation ---
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for state_norm, action_norm, future_norm, state_raw, action_raw, future_raw in val_loader:
            state_norm = state_norm.to(device)
            action_norm = action_norm.to(device)
            future_norm = future_norm.to(device)
            state_raw = state_raw.to(device)
            action_raw = action_raw.to(device)

            s_pred, _, _ = model.forward_latent(state_norm, action_norm)
            delta_acc_trans, delta_acc_rot = model.prober(s_pred)
            x0 = state_raw[:, H - 1, :9]
            motor_forces_seq = action_raw[:, H:, :4]
            pred_states_phys = dki_integrate(
                x0, motor_forces_seq,
                delta_acc_trans, delta_acc_rot,
                QUAD_PARAMS, dt=0.05,
            )
            pred_norm = (pred_states_phys - state_mean_t) / state_std_t
            val_loss += torch.mean((pred_norm - future_norm) ** 2).item()

    avg_val = val_loss / len(val_loader)
    val_losses.append(avg_val)

    print(f"E {epoch+1:3d}/{EPOCHS} | Train: {avg_train:.4f} | Val: {avg_val:.4f}")

    # Early stopping check
    if epoch > 10 and avg_val > 2.0 * min(val_losses[:-1]):
        print("  Val loss diverging, reducing LR...")
        for pg in optimizer.param_groups:
            pg['lr'] *= 0.5

# Save
torch.save(model.state_dict(), "skyjepa_dki_model.pth")
np.save("dki_stage2_train_loss.npy", np.array(train_losses))
np.save("dki_stage2_val_loss.npy", np.array(val_losses))

print(f"\nSaved: skyjepa_dki_model.pth")
print(f"Final: Train={avg_train:.4f}, Val={avg_val:.4f}")
