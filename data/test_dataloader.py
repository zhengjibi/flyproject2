from dataset import QuadrotorDataset

from torch.utils.data import DataLoader



# 创建Dataset

dataset = QuadrotorDataset(
    "trajectory.npy"
)



# 创建DataLoader

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True
)



# 取一个batch

x,y = next(iter(loader))


print("input batch:")
print(x.shape)


print("target batch:")
print(y.shape)