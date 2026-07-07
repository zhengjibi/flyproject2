import torch
import matplotlib.pyplot as plt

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
# 加载数据
# =====================

dataset = QuadrotorDataset(
    "data/trajectory.npy"
)



# 随机选择一个样本

x,y = dataset[100]


# 增加batch维度

x_input = x.unsqueeze(0).to(device)



# =====================
# 加载模型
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
# 预测
# =====================

with torch.no_grad():

    pred = model(
        x_input
    )



# 去掉batch维度

pred = pred.squeeze(0).cpu()



print("prediction shape:")
print(pred.shape)



print("real shape:")
print(y.shape)



# =====================
# 三维轨迹
# =====================

fig = plt.figure()

ax = fig.add_subplot(
    111,
    projection="3d"
)



# 真实未来轨迹

ax.plot(
    y[:,0],
    y[:,1],
    y[:,2],
    label="Ground Truth"
)



# 预测轨迹

ax.plot(
    pred[:,0],
    pred[:,1],
    pred[:,2],
    label="Prediction"
)



ax.set_xlabel("X")

ax.set_ylabel("Y")

ax.set_zlabel("Z")


ax.legend()


plt.show()