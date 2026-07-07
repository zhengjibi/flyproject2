import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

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
# dataset
# =====================

dataset = QuadrotorDataset(
    "data/test_trajectory.npy"
)


loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=False
)



# =====================
# model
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
# calculate errors
# =====================

position_errors = []
velocity_errors = []
attitude_errors = []


with torch.no_grad():

    for x,y in loader:

        x=x.to(device)
        y=y.to(device)


        pred=model(x)


        # position
        pred_pos = pred[:,:,0:3]
        true_pos = y[:,:,0:3]


        pos_error = torch.norm(
            pred_pos-true_pos,
            dim=2
        )


        # velocity
        pred_vel = pred[:,:,3:6]
        true_vel = y[:,:,3:6]


        vel_error = torch.norm(
            pred_vel-true_vel,
            dim=2
        )


        # attitude
        pred_att = pred[:,:,6:9]
        true_att = y[:,:,6:9]


        att_error = torch.norm(
            pred_att-true_att,
            dim=2
        )


        position_errors.append(
            pos_error.cpu()
        )

        velocity_errors.append(
            vel_error.cpu()
        )

        attitude_errors.append(
            att_error.cpu()
        )



position_errors = torch.cat(
    position_errors,
    dim=0
)

velocity_errors = torch.cat(
    velocity_errors,
    dim=0
)

attitude_errors = torch.cat(
    attitude_errors,
    dim=0
)



# average over samples

pos_curve = position_errors.mean(
    dim=0
)

vel_curve = velocity_errors.mean(
    dim=0
)

att_curve = attitude_errors.mean(
    dim=0
)



print("Position Error:")
print(pos_curve)


print("\nVelocity Error:")
print(vel_curve)


print("\nAttitude Error:")
print(att_curve)



# =====================
# plot
# =====================

steps = np.arange(
    1,21
)


plt.figure(
    figsize=(8,5)
)


plt.plot(
    steps,
    pos_curve.numpy(),
    marker="o",
    label="Position"
)


plt.plot(
    steps,
    vel_curve.numpy(),
    marker="s",
    label="Velocity"
)


plt.plot(
    steps,
    att_curve.numpy(),
    marker="^",
    label="Attitude"
)



plt.xlabel(
    "Prediction Horizon"
)


plt.ylabel(
    "Error"
)


plt.title(
    "State Prediction Error"
)


plt.legend()


plt.grid()



plt.savefig(
    "state_error_curve.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()