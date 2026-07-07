from dataset import QuadrotorDataset



train_dataset = QuadrotorDataset(
    "train_trajectory.npy"
)


val_dataset = QuadrotorDataset(
    "val_trajectory.npy"
)


test_dataset = QuadrotorDataset(
    "test_trajectory.npy"
)



print("train:")
print(len(train_dataset))


print("validation:")
print(len(val_dataset))


print("test:")
print(len(test_dataset))