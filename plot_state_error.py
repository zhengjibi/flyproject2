"""
State prediction error visualization.
Combined plot showing position, velocity, and attitude errors over horizon.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

pos_error = np.load("eval_position_error.npy")
vel_error = np.load("eval_velocity_error.npy")
att_error = np.load("eval_attitude_error.npy")
steps = np.arange(1, len(pos_error) + 1)

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(steps, pos_error, 'o-', markersize=4, label='Position Error [m]',
        color='#2196F3', linewidth=2)
ax.plot(steps, vel_error, 's-', markersize=4, label='Velocity Error [m/s]',
        color='#4CAF50', linewidth=2)
ax.plot(steps, att_error, '^-', markersize=4, label='Attitude Error [deg]',
        color='#FF5722', linewidth=2)

ax.set_xlabel('Prediction Horizon (steps)', fontsize=12)
ax.set_ylabel('Error', fontsize=12)
ax.set_title('SkyJEPA State Prediction Error\nPosition, Velocity & Attitude over 20-step Horizon',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Annotation
ax.annotate(f'Final: {pos_error[-1]:.2f}m',
            xy=(19, pos_error[-1]), xytext=(14, pos_error[-1] * 1.5),
            arrowprops=dict(arrowstyle='->', color='#2196F3'),
            fontsize=9, color='#2196F3')
ax.annotate(f'Final: {att_error[-1]:.0f}°',
            xy=(19, att_error[-1]), xytext=(12, att_error[-1] * 1.3),
            arrowprops=dict(arrowstyle='->', color='#FF5722'),
            fontsize=9, color='#FF5722')

plt.tight_layout()
plt.savefig("state_error_curve.png", dpi=300, bbox_inches='tight')
print("Saved: state_error_curve.png")
plt.close()
