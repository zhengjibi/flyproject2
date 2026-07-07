from dataset import QuadrotorDataset



dataset = QuadrotorDataset(
    "trajectory.npy"
)


print("dataset size:")
print(len(dataset))


x,y = dataset[0]


print("input shape:")
print(x.shape)


print("target shape:")
print(y.shape)