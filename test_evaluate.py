import torch
import numpy as np

from torch.utils.data import DataLoader

from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA



device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)



# =====================
# 加载轨迹数据
# =====================

test_dataset = QuadrotorDataset(
    "data/test_trajectory.npy"
)


# =====================
# dataset
# =====================

test_dataset = QuadrotorDataset(
    "data/test_trajectory.npy"
)



test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)



print("test samples:")
print(len(test_dataset))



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



mse_list=[]

mae_list=[]

ade_list=[]



# =====================
# evaluation
# =====================

with torch.no_grad():


    for x,y in test_loader:


        x=x.to(device)

        y=y.to(device)



        pred=model(x)



        pred=pred.cpu().numpy()

        y=y.cpu().numpy()



        mse=np.mean(
            (pred-y)**2
        )


        mae=np.mean(
            np.abs(pred-y)
        )



        distance=np.sqrt(
            np.sum(
                (
                    pred[:,:,:3]
                    -
                    y[:,:,:3]
                )**2,
                axis=2
            )
        )


        ade=np.mean(distance)



        mse_list.append(mse)

        mae_list.append(mae)

        ade_list.append(ade)



print("===================")

print("Test Result")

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