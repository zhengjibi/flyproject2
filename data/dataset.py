"""
QuadrotorDataset：滑动窗口数据集，用于 JEPA 风格的动力学学习。
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class QuadrotorDataset(Dataset):
    """滑动窗口数据集，每个样本返回 state_full、action_full、future_state。"""

    def __init__(
        self,
        data_path,
        history_length=10,
        future_length=20,
    ):
        # data shape: (num_traj, steps, 13)，0-8=状态, 9-12=动作
        raw = np.load(data_path)
        self.states = raw[:, :, :9]
        self.actions = raw[:, :, 9:]

        self.history_length = history_length
        self.future_length = future_length
        self.total_length = history_length + future_length  # H + T

        self.samples = []
        self._create_samples()

    def _create_samples(self):
        """构建 (traj_idx, start_idx) 样本索引对。"""
        num_traj = self.states.shape[0]
        for traj_idx in range(num_traj):
            traj_len = self.states.shape[1]
            max_start = traj_len - self.total_length
            for start in range(max_start):
                self.samples.append((traj_idx, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        traj_idx, start = self.samples[index]
        H = self.history_length
        T = self.future_length

        # state_full: 从 t-H 开始的 H+T 步
        state_full = self.states[traj_idx, start:start + H + T]
        # action_full: 从 t-H 开始的 H+T 步
        action_full = self.actions[traj_idx, start:start + H + T]
        # future_state: t+1 到 t+T 共 T 步
        future_state = self.states[traj_idx, start + H:start + H + T]

        return (
            torch.tensor(state_full, dtype=torch.float32),
            torch.tensor(action_full, dtype=torch.float32),
            torch.tensor(future_state, dtype=torch.float32),
        )
