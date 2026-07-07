"""Plot joint training loss curve."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

train_loss = np.load("loss_history.npy")
val_loss = np.load("val_loss_history.npy")
epochs = range(1, len(train_loss) + 1)

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.plot(epochs, train_loss, 'o-', markersize=3, linewidth=1.5,
        label='Train Loss (Total)', color='#2196F3')
ax.plot(epochs, val_loss, 's-', markersize=3, linewidth=1.5,
        label='Validation Loss (Total)', color='#FF5722')

ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Loss', fontsize=12)
ax.set_title('SkyJEPA Joint Training\n(Latent Prediction + SIGReg + State Reconstruction)',
             fontsize=13, fontweight='bold')
ax.set_yscale('log')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Annotate final values
ax.annotate(f'Train: {train_loss[-1]:.4f}',
            xy=(len(epochs), train_loss[-1]),
            xytext=(len(epochs)*0.7, train_loss[-1]*1.5),
            arrowprops=dict(arrowstyle='->', color='#2196F3'),
            fontsize=9, color='#2196F3')
ax.annotate(f'Val: {val_loss[-1]:.4f}',
            xy=(len(epochs), val_loss[-1]),
            xytext=(len(epochs)*0.7, val_loss[-1]*0.5),
            arrowprops=dict(arrowstyle='->', color='#FF5722'),
            fontsize=9, color='#FF5722')

plt.tight_layout()
plt.savefig("loss_curves.png", dpi=200, bbox_inches='tight')
print("Saved: loss_curves.png")
print(f"  Final Train: {train_loss[-1]:.4f}")
print(f"  Final Val:   {val_loss[-1]:.4f}")
plt.close()
