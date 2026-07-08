"""3D trajectory prediction visualization."""
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

state_mean = np.load("data/state_mean.npy")
state_std = np.load("data/state_std.npy")

dataset = QuadrotorDataset("data/test_trajectory.npy")
state_full, action_full, future_state = dataset[0]

model = SkyJEPA(use_physics_prober=False, predictor_hidden_dim=64, prober_hidden_dim=128).to(device)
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
future = future_state.numpy()
history = state_full.numpy()

H = 10
past_xyz = history[:H, :3]
true_xyz = future[:, :3]
pred_xyz = pred.numpy()[:, :3]

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')
ax.plot(past_xyz[:, 0], past_xyz[:, 1], past_xyz[:, 2],
        'o-', linewidth=2, markersize=3, label='History (10 steps)', color='gray', alpha=0.7)
ax.plot(true_xyz[:, 0], true_xyz[:, 1], true_xyz[:, 2],
        '-', linewidth=3, label='Ground Truth (20 steps)', color='blue')
ax.plot(pred_xyz[:, 0], pred_xyz[:, 1], pred_xyz[:, 2],
        '--', linewidth=3, marker='^', markersize=4, label='SkyJEPA Prediction', color='red')
ax.set_xlabel('X [m]')
ax.set_ylabel('Y [m]')
ax.set_zlabel('Z [m]')
ax.set_title('SkyJEPA: Trajectory Prediction\n(JEPA Latent Dynamics + Prober)')
ax.legend()

plt.tight_layout()
plt.savefig("SkyJEPA_prediction_result.png", dpi=300, bbox_inches='tight')
print("Saved: SkyJEPA_prediction_result.png")
plt.close()
