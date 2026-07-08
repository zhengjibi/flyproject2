"""长时域预测误差曲线：展示位置误差随预测步数的变化。"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 加载 evaluate.py 预计算好的误差曲线
pos_error = np.load("eval_position_error.npy")
vel_error = np.load("eval_velocity_error.npy")
att_error = np.load("eval_attitude_error.npy")

steps = np.arange(1, len(pos_error) + 1)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

# 位置误差
axes[0].plot(steps, pos_error, 'o-', markersize=4, color='#2196F3', linewidth=2)
axes[0].fill_between(steps, 0, pos_error, alpha=0.15, color='#2196F3')
axes[0].set_xlabel('Prediction Horizon (steps)')
axes[0].set_ylabel('Position RMSE [m]')
axes[0].set_title('Position Error')
axes[0].grid(True, alpha=0.3)

# 速度误差
axes[1].plot(steps, vel_error, 's-', markersize=4, color='#4CAF50', linewidth=2)
axes[1].fill_between(steps, 0, vel_error, alpha=0.15, color='#4CAF50')
axes[1].set_xlabel('Prediction Horizon (steps)')
axes[1].set_ylabel('Velocity RMSE [m/s]')
axes[1].set_title('Velocity Error')
axes[1].grid(True, alpha=0.3)

# 姿态误差
axes[2].plot(steps, att_error, '^-', markersize=4, color='#FF5722', linewidth=2)
axes[2].fill_between(steps, 0, att_error, alpha=0.15, color='#FF5722')
axes[2].set_xlabel('Prediction Horizon (steps)')
axes[2].set_ylabel('Attitude Error [deg]')
axes[2].set_title('Attitude Error')
axes[2].grid(True, alpha=0.3)

plt.suptitle('SkyJEPA: Long-Horizon Prediction Error\n(JEPA Latent Dynamics + Physics-Inspired Prober)',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("long_horizon_error.png", dpi=300, bbox_inches='tight')
print(f"Saved: long_horizon_error.png")
print(f"  Final pos error: {pos_error[-1]:.4f} m")
print(f"  Final vel error: {vel_error[-1]:.4f} m/s")
print(f"  Final att error: {att_error[-1]:.4f} deg")
plt.close()
