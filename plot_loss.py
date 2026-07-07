"""Plot training loss curves for both stages."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Stage 1
train_loss = np.load("loss_history.npy")
val_loss = np.load("val_loss_history.npy")
epochs = range(1, len(train_loss) + 1)

axes[0].plot(epochs, train_loss, 'o-', markersize=3, label='Train Loss')
axes[0].plot(epochs, val_loss, 's-', markersize=3, label='Val Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss (Latent Space)')
axes[0].set_title('Stage 1: JEPA + SIGReg Training')
axes[0].set_yscale('log')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Stage 2
try:
    s2_train = np.load("stage2_train_loss.npy")
    s2_val = np.load("stage2_val_loss.npy")
    epochs2 = range(1, len(s2_train) + 1)

    axes[1].plot(epochs2, s2_train, 'o-', markersize=3, label='Train Loss')
    axes[1].plot(epochs2, s2_val, 's-', markersize=3, label='Val Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MSE (State Space)')
    axes[1].set_title('Stage 2: Prober Training')
    axes[1].set_yscale('log')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
except FileNotFoundError:
    axes[1].text(0.5, 0.5, 'Stage 2 loss files not found',
                 ha='center', va='center', transform=axes[1].transAxes)
    axes[1].set_title('Stage 2: Prober Training (N/A)')

plt.suptitle('SkyJEPA Training Curves', fontsize=14)
plt.tight_layout()
plt.savefig("loss_curves.png", dpi=200, bbox_inches='tight')
print("Saved: loss_curves.png")
plt.close()
