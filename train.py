import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader, random_split

from data.dataset import QuadrotorDataset
from models.skyjepa import SkyJEPA



# =====================
# 参数
# =====================

batch_size = 64

epochs = 20

learning_rate = 1e-3



device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


print("device:")
print(device)



# =====================
# 数据
# =====================

train_dataset = QuadrotorDataset(
    "data/train_trajectory.npy"
)


val_dataset = QuadrotorDataset(
    "data/val_trajectory.npy"
)


# =====================
# train / validation split
# =====================




train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)



val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False
)



print("train dataset:")
print(len(train_dataset))


print("validation dataset:")
print(len(val_dataset))



# =====================
# 模型
# =====================

model = SkyJEPA()

model = model.to(device)



# =====================
# Loss
# =====================

criterion = nn.MSELoss()



# =====================
# 优化器
# =====================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)



# 保存loss

loss_history = []

val_loss_history = []



# =====================
# Training
# =====================

for epoch in range(epochs):


    # =====================
    # train
    # =====================

    model.train()


    total_loss = 0



    for x, y in train_loader:


        x = x.to(device)

        y = y.to(device)



        pred = model(x)



        loss = criterion(
            pred,
            y
        )



        optimizer.zero_grad()


        loss.backward()


        optimizer.step()



        total_loss += loss.item()



    avg_loss = (
        total_loss / len(train_loader)
    )



    # =====================
    # validation
    # =====================

    model.eval()


    val_total_loss = 0



    with torch.no_grad():


        for x, y in val_loader:


            x = x.to(device)

            y = y.to(device)



            pred = model(x)



            loss = criterion(
                pred,
                y
            )



            val_total_loss += loss.item()



    avg_val_loss = (
        val_total_loss / len(val_loader)
    )



    # 保存每轮loss

    loss_history.append(
        avg_loss
    )


    val_loss_history.append(
        avg_val_loss
    )



    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Train Loss: {avg_loss:.6f} "
        f"Val Loss: {avg_val_loss:.6f}"
    )



# =====================
# 保存模型
# =====================

torch.save(
    model.state_dict(),
    "skyjepa_model.pth"
)



# 保存loss曲线数据

np.save(
    "loss_history.npy",
    loss_history
)



np.save(
    "val_loss_history.npy",
    val_loss_history
)



print("Training finished!")