"""MPPI 控制器，使用 SkyJEPA 世界模型进行采样优化控制。"""

import torch
import numpy as np


class MPPIController:
    """基于 SkyJEPA 世界模型的 MPPI 控制器。

    MPPI 流程：采样 K 条动作序列 -> 世界模型 rollout -> 计算代价 ->
    重要性加权 -> 更新均值动作 -> 执行首动作（滚动时域）。
    """

    def __init__(
        self,
        model,
        state_mean=None,
        state_std=None,
        horizon=20,
        num_samples=200,
        temperature=1.0,
        noise_std=0.5,
        action_dim=4,
        state_dim=9,
        dt=0.05,
        device=None,
    ):
        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples  # K
        self.temperature = temperature  # λ
        self.noise_std = noise_std      # σ
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.dt = dt

        try:
            self.device = device or next(model.parameters()).device
        except StopIteration:
            self.device = device or torch.device("cpu")

        if state_mean is not None:
            self.state_mean = torch.tensor(state_mean, dtype=torch.float32, device=self.device)
            self.state_std = torch.tensor(state_std, dtype=torch.float32, device=self.device)
        else:
            self.state_mean = torch.zeros(state_dim, device=self.device)
            self.state_std = torch.ones(state_dim, device=self.device)

        # 均值动作序列，首次调用 control 时初始化
        self.action_mean = None

        # 调试用代价历史
        self.cost_history = []

    def _init_action_mean(self, batch_size=1):
        """初始化均值动作序列为悬停推力。"""
        # 悬停：1.3kg 四旋翼，每个电机约 3.19N
        hover_thrust = 1.3 * 9.81 / 4.0
        mean = torch.full(
            (batch_size, self.horizon, self.action_dim),
            hover_thrust,
            device=self.device,
        )
        return mean

    def _sample_actions(self, mean, std):
        """在均值附近采样 K 条动作序列。"""
        K = self.num_samples
        noise = torch.randn(K, *mean.shape, device=self.device) * std
        actions = mean.unsqueeze(0) + noise
        # 截断到合理范围 [0, 20]
        actions = torch.clamp(actions, 0.0, 20.0)
        return actions

    def _rollout(self, state_history, action_history, action_seq):
        """用给定动作序列在世界模型中 rollout。"""
        K, batch, T, _ = action_seq.shape
        H = state_history.shape[1]

        # 将历史扩展到 K 个采样
        state_history_exp = state_history.unsqueeze(0).expand(K, -1, -1, -1)
        action_history_exp = action_history.unsqueeze(0).expand(K, -1, -1, -1)

        # 合并 K 和 batch 维度
        state_history_merged = state_history_exp.reshape(K * batch, H, self.state_dim)
        action_history_merged = action_history_exp.reshape(K * batch, H, self.action_dim)

        # 拼接完整动作序列：历史 + 未来
        action_full_merged = torch.cat([
            action_history_merged,
            action_seq.reshape(K * batch, T, self.action_dim),
        ], dim=1)

        # 拼接完整状态序列：历史 + 占位未来
        state_full_merged = torch.cat([
            state_history_merged,
            torch.zeros(K * batch, T, self.state_dim, device=self.device),
        ], dim=1)

        # 归一化
        state_full_norm = (state_full_merged - self.state_mean) / self.state_std
        action_full_norm = action_full_merged / 10.0

        # SkyJEPA 前向
        with torch.no_grad():
            pred_norm = self.model(state_full_norm, action_full_norm)
            pred = pred_norm * self.state_std + self.state_mean

        pred_states = pred.reshape(K, batch, T, self.state_dim)
        return pred_states

    def _compute_cost(self, states, ref_trajectory, actions, Q, R):
        """计算轨迹代价: S = Σ_t (x-x_ref)^T Q (x-x_ref) + u^T R u。"""
        K, batch, T, _ = states.shape

        # 状态跟踪误差
        state_error = states - ref_trajectory.unsqueeze(0)
        state_cost = (state_error ** 2) * Q.view(1, 1, 1, -1)
        state_cost = state_cost.sum(dim=-1).sum(dim=-1)

        # 控制代价
        action_cost = (actions ** 2) * R.view(1, 1, 1, -1)
        action_cost = action_cost.sum(dim=-1).sum(dim=-1)

        total_cost = state_cost + action_cost
        return total_cost

    def control(self, state_history, action_history, ref_trajectory,
                Q=None, R=None, noise_std=None):
        """MPPI 控制：计算当前最优动作。"""
        batch = state_history.shape[0]
        T = min(self.horizon, ref_trajectory.shape[1])
        std = noise_std if noise_std is not None else self.noise_std

        # 默认代价权重
        if Q is None:
            Q = torch.tensor([10.0, 10.0, 10.0,  # 位置
                              1.0, 1.0, 1.0,      # 速度
                              0.5, 0.5, 0.5],     # 姿态
                             device=self.device)
        if R is None:
            R = torch.tensor([0.01, 0.01, 0.01, 0.01], device=self.device)

        # 初始化或更新均值动作序列
        if self.action_mean is None or self.action_mean.shape[0] != batch:
            self.action_mean = self._init_action_mean(batch)
        else:
            # 滚动时域：丢弃首动作，尾部追加末动作副本
            self.action_mean = torch.cat([
                self.action_mean[:, 1:, :],
                self.action_mean[:, -1:, :],
            ], dim=1)

        if self.action_mean.shape[1] != T:
            self.action_mean = self._init_action_mean(batch)

        # 1. 采样 K 条动作序列
        action_samples = self._sample_actions(self.action_mean, std)

        # 2. 世界模型 rollout
        pred_states = self._rollout(state_history, action_history, action_samples)

        # 3. 计算代价
        ref = ref_trajectory[:, :T, :].to(self.device)
        costs = self._compute_cost(pred_states[:, :, :T, :], ref,
                                    action_samples[:, :, :T, :], Q, R)

        # 4. 重要性权重
        min_cost = costs.min(dim=0, keepdim=True)[0]
        exp_costs = torch.exp(-(costs - min_cost) / self.temperature)
        weights = exp_costs / (exp_costs.sum(dim=0, keepdim=True) + 1e-8)

        # 5. 更新均值动作序列
        weights_expanded = weights.unsqueeze(-1).unsqueeze(-1)
        self.action_mean = (weights_expanded * action_samples).sum(dim=0)

        # 6. 取首动作执行
        optimal_action = self.action_mean[:, 0, :]

        self.cost_history.append(min_cost.mean().item())

        info = {
            'action_mean': self.action_mean.clone(),
            'min_cost': min_cost.mean().item(),
            'mean_cost': costs.mean().item(),
            'weights_entropy': -(weights * torch.log(weights + 1e-8)).sum(dim=0).mean().item(),
        }

        return optimal_action, info

    def reset(self):
        """重置控制器状态。"""
        self.action_mean = None
        self.cost_history = []


def test_mppi():
    """用随机模型快速测试 MPPI 控制器。"""
    print("Testing MPPI controller...")

    class DummyModel(torch.nn.Module):
        def forward(self, state_full, action_full):
            H = 10
            x_last = state_full[:, H-1:H, :9]
            return x_last.repeat(1, 20, 1)

    dummy = DummyModel()
    controller = MPPIController(
        dummy,
        horizon=20,
        num_samples=50,
        temperature=0.5,
        noise_std=0.3,
    )

    # 虚构历史数据
    state_hist = torch.zeros(1, 10, 9)
    action_hist = torch.ones(1, 10, 4) * 3.19  # 悬停推力
    ref_traj = torch.zeros(1, 20, 9)
    ref_traj[0, :, 2] = 3.0  # 目标高度

    action, info = controller.control(state_hist, action_hist, ref_traj)
    print(f"  Optimal action: {action}")
    print(f"  Min cost: {info['min_cost']:.4f}")
    print(f"  Mean cost: {info['mean_cost']:.4f}")
    print(f"  Weights entropy: {info['weights_entropy']:.4f}")
    print("MPPI test passed!")


if __name__ == "__main__":
    test_mppi()
