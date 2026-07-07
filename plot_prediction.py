import torch
import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D

from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA



# =====================
# device
# =====================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)



# =====================
# test dataset
# =====================

dataset = QuadrotorDataset(
    "data/test_trajectory.npy"
)



# 取第一个测试样本

history, future = dataset[0]



# 增加batch维度

x = history.unsqueeze(0)



# =====================
# load model
# =====================

model = SkyJEPA()


model.load_state_dict(
    torch.load(
        "skyjepa_model.pth",
        weights_only=True,
        map_location=device
    )
)


model.to(device)

model.eval()



# =====================
# prediction
# =====================

with torch.no_grad():

    x = x.to(device)

    pred = model(x)



pred = pred.cpu().numpy()[0]


history = history.numpy()

future = future.numpy()



# =====================
# extract xyz
# =====================

past_xyz = history[:,0:3]

true_xyz = future[:,0:3]

pred_xyz = pred[:,0:3]



# =====================
# plot
# =====================

fig = plt.figure(
    figsize=(8,6)
)


ax = fig.add_subplot(
    111,
    projection="3d"
)



# past

# History

ax.plot(
    past_xyz[:,0],
    past_xyz[:,1],
    past_xyz[:,2],
    marker="o",
    linewidth=2,
    label="History"
)



# Ground Truth

ax.plot(
    true_xyz[:,0],
    true_xyz[:,1],
    true_xyz[:,2],
    linewidth=3,
    label="Ground Truth"
)



# Prediction

ax.plot(
    pred_xyz[:,0],
    pred_xyz[:,1],
    pred_xyz[:,2],
    linestyle="--",
    linewidth=3,
    marker="^",
    label="Prediction"
)


ax.set_xlabel(
    "X"
)

ax.set_ylabel(
    "Y"
)

ax.set_zlabel(
    "Z"
)



ax.set_title(
    "SkyJEPA Trajectory Prediction"
)



ax.legend()

plt.savefig(
    "SkyJEPA_prediction_result.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()