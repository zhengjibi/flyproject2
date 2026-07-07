import torch
import numpy as np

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
    "data/trajectory.npy"
)



# =====================
# model
# =====================

model = SkyJEPA()


model.load_state_dict(
    torch.load(
        "skyjepa_model.pth",
        map_location=device
    )
)


model.to(device)

model.eval()



# =====================
# evaluation
# =====================

mse_list = []
mae_list = []
ade_list = []


# 测试1000个样本

num_test = 1000



with torch.no_grad():

    for i in range(num_test):


        x,y = dataset[i]


        x = x.unsqueeze(0).to(device)



        pred = model(x)


        pred = pred.squeeze(0).cpu()



        # numpy

        pred_np = pred.numpy()

        y_np = y.numpy()



        # =================
        # MSE
        # =================

        mse = np.mean(
            (pred_np-y_np)**2
        )


        # =================
        # MAE
        # =================

        mae = np.mean(
            np.abs(pred_np-y_np)
        )



        # =================
        # ADE
        # 只计算 xyz
        # =================

        distance = np.sqrt(
            np.sum(
                (
                    pred_np[:,:3]
                    -
                    y_np[:,:3]
                )**2,
                axis=1
            )
        )


        ade = np.mean(distance)



        mse_list.append(mse)

        mae_list.append(mae)

        ade_list.append(ade)



print("===================")

print("Evaluation Result")

print("===================")


print(
    "MSE:",
    np.mean(mse_list)
)


print(
    "MAE:",
    np.mean(mae_list)
)


print(
    "ADE:",
    np.mean(ade_list)
)