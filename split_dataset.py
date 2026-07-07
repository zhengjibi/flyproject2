import numpy as np


# =====================
# load original data
# =====================

data = np.load(
    "data/trajectory.npy"
)


print("original:")
print(data.shape)



# =====================
# split trajectory
# =====================

train_data = data[:700]

val_data = data[700:850]

test_data = data[850:]



print("train:")
print(train_data.shape)


print("validation:")
print(val_data.shape)


print("test:")
print(test_data.shape)



# =====================
# save
# =====================

np.save(
    "data/train_trajectory.npy",
    train_data
)


np.save(
    "data/val_trajectory.npy",
    val_data
)


np.save(
    "data/test_trajectory.npy",
    test_data
)


print("Dataset split finished!")