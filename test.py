"""Quick inference test for SkyJEPA."""
import torch
import numpy as np
from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

state_mean = np.load("data/state_mean.npy")
state_std = np.load("data/state_std.npy")

dataset = QuadrotorDataset("data/test_trajectory.npy")
state_full, action_full, future_state = dataset[0]

model = SkyJEPA(use_physics_prober=False).to(device)
model.load_state_dict(torch.load("skyjepa_model.pth", map_location=device,
                                  weights_only=True))
model.eval()

with torch.no_grad():
    sf_norm = (state_full - torch.tensor(state_mean)) / torch.tensor(state_std)
    af_norm = action_full / 10.0
    pred_norm = model(sf_norm.unsqueeze(0).to(device),
                       af_norm.unsqueeze(0).to(device))

pred_norm = pred_norm.cpu()[0]
pred = pred_norm * torch.tensor(state_std) + torch.tensor(state_mean)

print(f"Pred shape: {pred.shape}")
print(f"Pos X range: [{pred[:,0].min():.2f}, {pred[:,0].max():.2f}]")
print(f"Pos Y range: [{pred[:,1].min():.2f}, {pred[:,1].max():.2f}]")
print(f"Pos Z range: [{pred[:,2].min():.2f}, {pred[:,2].max():.2f}]")

# Simple error
err = torch.norm(pred[:, :3] - future_state[:, :3], dim=1)
print(f"Mean pos error: {err.mean():.3f} m")
print(f"Final pos error: {err[-1]:.3f} m")
