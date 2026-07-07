import numpy as np
import matplotlib.pyplot as plt



# =====================
# load loss
# =====================

train_loss = np.load(
    "loss_history.npy"
)


val_loss = np.load(
    "val_loss_history.npy"
)



epochs = range(
    1,
    len(train_loss)+1
)



# =====================
# plot
# =====================

plt.figure(
    figsize=(7,5)
)



plt.plot(
    epochs,
    train_loss,
    marker="o",
    label="Train Loss"
)



plt.plot(
    epochs,
    val_loss,
    marker="s",
    label="Validation Loss"
)



plt.xlabel(
    "Epoch"
)


plt.ylabel(
    "MSE Loss"
)

plt.yscale("log")


plt.title(
    "SkyJEPA Training and Validation Loss"
)


plt.legend()


plt.grid(True)



plt.show()