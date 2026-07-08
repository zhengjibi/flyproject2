# MPPI闭环追踪演示
# 对比开环预测 vs MPPI闭环控制的效果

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

state_mean = np.load("data/state_mean.npy")
state_std = np.load("data/state_std.npy")

model = SkyJEPA(use_physics_prober=False, predictor_hidden_dim=64, prober_hidden_dim=128).to(device)
model.load_state_dict(torch.load("skyjepa_model.pth", map_location=device, weights_only=True))
model.eval()
print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} params")

dataset = QuadrotorDataset("data/test_trajectory.npy")
state_full, action_full, future_state = dataset[0]

H = 10
T = 20

# ===== 1. 开环预测 =====
print("\n[1/3] 开环预测...")
sf_norm = (state_full.unsqueeze(0).to(device) - torch.tensor(state_mean, device=device)) / torch.tensor(state_std, device=device)
af_norm = action_full.unsqueeze(0).to(device) / 10.0

with torch.no_grad():
    pred_norm = model(sf_norm, af_norm)
    pred_open = pred_norm[0].cpu() * torch.tensor(state_std) + torch.tensor(state_mean)

true_future = future_state.numpy()

# ===== 2. MPPI闭环追踪 =====
print("[2/3] MPPI闭环追踪（需要一分钟左右）...")

controller = MPPIController(
    model,
    state_mean=state_mean,
    state_std=state_std,
    horizon=T,
    num_samples=100,
    temperature=0.5,
    noise_std=0.3,
    device=device,
)

state_hist = state_full[:H].unsqueeze(0).numpy()
action_hist = action_full[:H].unsqueeze(0).numpy()
ref_traj = true_future[:T].reshape(1, T, 9)

tracked_states = []

for step in range(T):
    remaining = T - step
    ref = ref_traj[:, :remaining, :]

    opt_action, info = controller.control(
        torch.tensor(state_hist, device=device),
        torch.tensor(action_hist, device=device),
        torch.tensor(ref, device=device),
    )

    # 用名义动力学模拟执行效果
    opt_action_np = opt_action.cpu().numpy().reshape(1, 1, 4)
    from models.prober import dki_integrate

    current_state_t = torch.tensor(state_hist[:, -1, :9], device=device).float()
    action_1step = torch.tensor(opt_action_np, device=device).float()
    delta_zero = torch.zeros(1, 1, 3, device=device)

    params = {'mass': 1.3, 'J': np.diag([0.02, 0.02, 0.03]), 'l': 0.2, 'k_m': 0.05, 'g': 9.81}
    next_phys = dki_integrate(current_state_t, action_1step, delta_zero, delta_zero, params, dt=0.05)
    next_state = next_phys[0, 0].cpu().numpy()
    tracked_states.append(next_state)

    # 滑动窗口
    state_hist = np.concatenate([state_hist[:, 1:, :], next_state.reshape(1, 1, 9)], axis=1)
    action_hist = np.concatenate([action_hist[:, 1:, :], opt_action_np], axis=1)

    if (step + 1) % 5 == 0:
        print(f"  Step {step+1}/{T} | Cost: {info['min_cost']:.1f} | "
              f"Action: [{opt_action_np[0,0,0]:.2f}, {opt_action_np[0,0,1]:.2f}, "
              f"{opt_action_np[0,0,2]:.2f}, {opt_action_np[0,0,3]:.2f}]")

tracked = np.stack(tracked_states, axis=0)

# ===== 3. 画图 =====
print("[3/3] 画图中...")

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# 3D轨迹
ax = fig.add_subplot(2, 2, 1, projection='3d')
past = state_full[:H, :3].numpy()
ax.plot(past[:, 0], past[:, 1], past[:, 2], 'o-', linewidth=2, markersize=3,
        label='历史轨迹', color='gray', alpha=0.6)
ax.plot(true_future[:, 0], true_future[:, 1], true_future[:, 2],
        '-', linewidth=2.5, label='真值', color='blue')
ax.plot(pred_open[:, 0], pred_open[:, 1], pred_open[:, 2],
        '--', linewidth=2, label='开环预测', color='red', alpha=0.7)
ax.plot(tracked[:, 0], tracked[:, 1], tracked[:, 2],
        's-', linewidth=2, markersize=4, label='MPPI追踪', color='green')
ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
ax.set_title('3D轨迹对比')
ax.legend(fontsize=8)

# 位置误差
ax = axes[0, 1]
steps = np.arange(1, T+1)
open_pos_err = np.linalg.norm(pred_open[:, :3] - true_future[:, :3], axis=1)
mppi_pos_err = np.linalg.norm(tracked[:, :3] - true_future[:, :3], axis=1)
ax.plot(steps, open_pos_err, 'o-', markersize=3, label='开环', color='red')
ax.plot(steps, mppi_pos_err, 's-', markersize=3, label='MPPI闭环', color='green')
ax.set_xlabel('Step'); ax.set_ylabel('位置误差 [m]')
ax.set_title('位置追踪误差')
ax.legend(); ax.grid(True, alpha=0.3)

# 高度追踪
ax = axes[1, 0]
ax.plot(steps, true_future[:, 2], '-', linewidth=2, label='真值', color='blue')
ax.plot(steps, pred_open[:, 2], '--', linewidth=2, label='开环', color='red')
ax.plot(steps, tracked[:, 2], 's-', linewidth=1.5, markersize=3, label='MPPI', color='green')
ax.set_xlabel('Step'); ax.set_ylabel('Z [m]')
ax.set_title('高度追踪')
ax.legend(); ax.grid(True, alpha=0.3)

# XY平面
ax = axes[1, 1]
ax.plot(true_future[:, 0], true_future[:, 1], '-', linewidth=2, label='真值', color='blue')
ax.plot(pred_open[:, 0], pred_open[:, 1], '--', linewidth=2, label='开环', color='red')
ax.plot(tracked[:, 0], tracked[:, 1], 's-', linewidth=1.5, markersize=3, label='MPPI', color='green')
ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]')
ax.set_title('XY平面追踪')
ax.legend(); ax.grid(True, alpha=0.3); ax.axis('equal')

plt.suptitle('SkyJEPA + MPPI 闭环控制效果\n'
             f'(开环平均误差: {open_pos_err.mean():.2f}m | '
             f'MPPI平均误差: {mppi_pos_err.mean():.2f}m)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("MPPI_tracking_demo.png", dpi=200, bbox_inches='tight')
print(f"\nSaved: MPPI_tracking_demo.png")
print(f"开环平均误差: {open_pos_err.mean():.2f} m")
print(f"MPPI闭环平均误差: {mppi_pos_err.mean():.2f} m")
print(f"提升: {(1 - mppi_pos_err.mean()/open_pos_err.mean())*100:.1f}%")
plt.close()
