"""
Joint training for SkyJEPA.

Key change from previous two-stage approach:
- Train encoder + predictor + prober JOINTLY
- Loss = L_pred (latent) + lambda_prober * L_state (state reconstruction)
- This ensures latents encode state-relevant information
- SIGReg still applied for anti-collapse
- Progressive horizon for stability
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA


BATCH_SIZE = 256
EPOCHS = 120
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0
SIGREG_WEIGHT = 0.01
PROBER_WEIGHT = 1.0     # state prediction weight (increased!)

INITIAL_HORIZON = 5
FINAL_HORIZON = 20
HORIZON_GROWTH_EPOCHS = 50

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ============================
# Data with normalization
# ============================

# Load full training data to compute normalization stats
train_raw = np.load("data/train_trajectory.npy")
states_raw = train_raw[:, :, :9]  # (N, T, 9)
state_mean = states_raw.reshape(-1, 9).mean(axis=0)
state_std = states_raw.reshape(-1, 9).std(axis=0) + 1e-8
print(f"State mean: {state_mean}")
print(f"State std:  {state_std}")
np.save("data/state_mean.npy", state_mean)
np.save("data/state_std.npy", state_std)


class NormalizedDataset(QuadrotorDataset):
    """Dataset that normalizes state features."""
    def __init__(self, data_path, history_length=10, future_length=20,
                 state_mean=None, state_std=None):
        super().__init__(data_path, history_length, future_length)
        self.state_mean = torch.tensor(state_mean, dtype=torch.float32)
        self.state_std = torch.tensor(state_std, dtype=torch.float32)

    def __getitem__(self, index):
        state_full, action_full, future_state = super().__getitem__(index)
        state_full = (state_full - self.state_mean) / self.state_std
        future_state = (future_state - self.state_mean) / self.state_std
        # Also normalize actions
        action_full = action_full / 10.0  # roughly normalize to ~1
        return state_full, action_full, future_state


train_dataset = NormalizedDataset("data/train_trajectory.npy",
                                   state_mean=state_mean, state_std=state_std)
val_dataset = NormalizedDataset("data/val_trajectory.npy",
                                 state_mean=state_mean, state_std=state_std)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=0, drop_last=True)

print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")


# ============================
# Model
# ============================

model = SkyJEPA(use_physics_prober=False, predictor_hidden_dim=64, prober_hidden_dim=128).to(device)
model.sigreg_weight = SIGREG_WEIGHT
print(f"Params: {sum(p.numel() for p in model.parameters()):,}")


# ============================
# Cosine schedule
# ============================

def cosine_schedule(optimizer, warmup_ratio=0.1, total_steps=1000, base_lr=3e-4):
    warmup_steps = int(total_steps * warmup_ratio)
    min_lr = 1e-5
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(min_lr / base_lr, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_current_horizon(epoch):
    if epoch >= HORIZON_GROWTH_EPOCHS:
        return FINAL_HORIZON
    frac = epoch / HORIZON_GROWTH_EPOCHS
    return INITIAL_HORIZON + int((FINAL_HORIZON - INITIAL_HORIZON) * frac)


# ============================
# Joint Training
# ============================

print("\n" + "=" * 55)
print("Joint Training: JEPA + Prober (end-to-end)")
print(f"Progressive horizon: {INITIAL_HORIZON} -> {FINAL_HORIZON}")
print(f"SIGReg weight: {SIGREG_WEIGHT}, Prober weight: {PROBER_WEIGHT}")
print("=" * 55)

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                              weight_decay=WEIGHT_DECAY)
total_steps = EPOCHS * len(train_loader)
scheduler = cosine_schedule(optimizer, warmup_ratio=0.1,
                             total_steps=total_steps, base_lr=LEARNING_RATE)

train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    current_horizon = get_current_horizon(epoch)
    model.future_len = current_horizon
    H = model.history_len
    T_cur = current_horizon

    # --- Train ---
    model.train()
    epoch_total = 0.0
    epoch_pred = 0.0
    epoch_sig = 0.0
    epoch_state = 0.0

    for state_full, action_full, future_state in train_loader:
        state_full = state_full.to(device)
        action_full = action_full.to(device)
        future_state = future_state.to(device)

        # Truncate to current horizon
        sf = state_full[:, :H + T_cur, :]
        af = action_full[:, :H + T_cur, :]
        fs = future_state[:, :T_cur, :]

        # 1. Latent prediction loss (JEPA)
        s_pred, s_target, s_t = model.forward_latent(sf, af)
        pred_loss = torch.mean((s_pred - s_target) ** 2)

        # 2. SIGReg
        sigreg_loss = (model.sigreg(s_pred) + model.sigreg(s_t.unsqueeze(1))) * 0.5

        # 3. State prediction loss (prober, gradients flow to encoder!)
        pred_states = model.prober(s_pred)
        state_loss = torch.mean((pred_states - fs) ** 2)

        # Combined loss
        total_loss = pred_loss + SIGREG_WEIGHT * sigreg_loss + PROBER_WEIGHT * state_loss

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        epoch_total += total_loss.item()
        epoch_pred += pred_loss.item()
        epoch_sig += sigreg_loss.item()
        epoch_state += state_loss.item()

    n = len(train_loader)
    avg_total = epoch_total / n
    train_losses.append(avg_total)

    # --- Validation ---
    model.eval()
    val_total = 0.0
    with torch.no_grad():
        for state_full, action_full, future_state in val_loader:
            sf = state_full[:, :H + T_cur, :].to(device)
            af = action_full[:, :H + T_cur, :].to(device)
            fs = future_state[:, :T_cur, :].to(device)

            s_pred, s_target, s_t = model.forward_latent(sf, af)
            pred_loss = torch.mean((s_pred - s_target) ** 2)
            sigreg_loss = (model.sigreg(s_pred) + model.sigreg(s_t.unsqueeze(1))) * 0.5
            pred_states = model.prober(s_pred)
            state_loss = torch.mean((pred_states - fs) ** 2)
            val_total += (pred_loss + SIGREG_WEIGHT * sigreg_loss + PROBER_WEIGHT * state_loss).item()

    avg_val = val_total / len(val_loader)
    val_losses.append(avg_val)
    lr = scheduler.get_last_lr()[0]
    print(f"E {epoch+1:3d}/{EPOCHS} T={T_cur:2d} | "
          f"Total: {avg_total:.4f} | Pred: {epoch_pred/n:.4f} | "
          f"SIG: {epoch_sig/n:.4f} | State: {epoch_state/n:.4f} | "
          f"Val: {avg_val:.4f} | LR: {lr:.2e}")

model.future_len = FINAL_HORIZON

# Save
torch.save(model.state_dict(), "skyjepa_model.pth")
# Also save normalization params for inference
np.save("loss_history.npy", np.array(train_losses))
np.save("val_loss_history.npy", np.array(val_losses))

print(f"\nSaved: skyjepa_model.pth")
print(f"Final: Train={avg_total:.4f}, Val={avg_val:.4f}")
