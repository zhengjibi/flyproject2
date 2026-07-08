"""将轨迹数据按 80/10/10 切分为训练/验证/测试集。"""
import numpy as np

# 加载合并数据 (轨迹数, 步数, 13)
data = np.load("data/trajectory.npy")
print(f"Original data shape: {data.shape}")

num_traj = data.shape[0]
indices = np.random.RandomState(42).permutation(num_traj)

n_train = int(num_traj * 0.80)
n_val = int(num_traj * 0.10)

train_idx = indices[:n_train]
val_idx = indices[n_train:n_train + n_val]
test_idx = indices[n_train + n_val:]

train_data = data[train_idx]
val_data = data[val_idx]
test_data = data[test_idx]

print(f"Train: {train_data.shape}")
print(f"Val:   {val_data.shape}")
print(f"Test:  {test_data.shape}")

np.save("data/train_trajectory.npy", train_data)
np.save("data/val_trajectory.npy", val_data)
np.save("data/test_trajectory.npy", test_data)
print("Dataset split finished!")
