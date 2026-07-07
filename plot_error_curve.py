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
# calculate error
# =====================

errors = []


with torch.no_grad():

    for x,y in loader:


        x=x.to(device)

        y=y.to(device)



        pred=model(x)


        # position xyz error

        pred_xyz = pred[:,:,0:3]

        true_xyz = y[:,:,0:3]


        error = torch.norm(
            pred_xyz-true_xyz,
            dim=2
        )


        errors.append(
            error.cpu()
        )



errors=torch.cat(
    errors,
    dim=0
)



# average over samples

mean_error = errors.mean(
    dim=0
)



print("error curve:")

print(mean_error)



# =====================
# plot
# =====================

steps=np.arange(
    1,
    21
)


plt.figure(
    figsize=(8,5)
)


plt.plot(
    steps,
    mean_error.numpy(),
    marker="o"
)


plt.xlabel(
    "Prediction Horizon"
)


plt.ylabel(
    "Position Error"
)


plt.title(
    "Long-horizon Prediction Error"
)


plt.grid()


plt.savefig(
    "long_horizon_error.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()