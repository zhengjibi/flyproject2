"""
QuadrotorDataset: sliding-window dataset that returns
(state_history, action_history, state_future, action_future_encoded)

Matches paper's formulation:
- State history X_t = [x_{t-H}, ..., x_t]        shape: (H, 9)
- Action history A_t for each rollout step k:
  z_{t+k} = Enc_φ([a_{t-H+k}, ..., a_{t+k}])
  We provide the full action sequence needed: (H+T, 4)
- Future states x_{t+1}, ..., x_{t+T}             shape: (T, 9)

For training, we additionally need state windows for computing target latents:
  s_{t+k} = Enc_θ([x_{t-H+k}, ..., x_{t+k}])
  So we provide full state sequence of length H+T.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class QuadrotorDataset(Dataset):
    """
    Sliding-window dataset for JEPA-style dynamics learning.

    Each sample returns:
        state_full:   (H+T, 9)   states from t-H to t+T-1
        action_full:  (H+T, 4)   actions from t-H to t+T-1
        future_state: (T, 9)      future states from t+1 to t+T
    """

    def __init__(
        self,
        data_path,
        history_length=10,
        future_length=20,
    ):
        # data shape: (num_traj, steps, 13) where dims 0-8=state, 9-12=action
        raw = np.load(data_path)
        self.states = raw[:, :, :9]   # (num_traj, steps, 9)
        self.actions = raw[:, :, 9:]  # (num_traj, steps, 4)

        self.history_length = history_length
        self.future_length = future_length
        self.total_length = history_length + future_length  # H + T

        self.samples = []
        self._create_samples()

    def _create_samples(self):
        """Create (traj_idx, start_idx) sample index pairs."""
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

        # state_full: H+T steps starting from t-H
        state_full = self.states[traj_idx, start:start + H + T]   # (H+T, 9)
        # action_full: H+T steps starting from t-H
        action_full = self.actions[traj_idx, start:start + H + T]  # (H+T, 4)
        # future_state: T steps from t+1 to t+T
        future_state = self.states[traj_idx, start + H:start + H + T]  # (T, 9)

        return (
            torch.tensor(state_full, dtype=torch.float32),
            torch.tensor(action_full, dtype=torch.float32),
            torch.tensor(future_state, dtype=torch.float32),
        )
