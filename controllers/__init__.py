"""
Model Predictive Path Integral (MPPI) Controller.

Paper Section IV-D: Uses the learned SkyJEPA world model for
sampling-based optimal control via path integral weighting.

MPPI algorithm:
1. Sample K action sequences from N(μ, Σ)
2. Roll out each sequence through the learned world model
3. Compute trajectory cost (tracking error + control effort)
4. Compute importance weights w_k = exp(-(S_k - min S) / λ)
5. Update mean action: μ = Σ w_k * a_k / Σ w_k
6. Execute first action, shift mean, repeat (receding horizon)
"""

import torch
import numpy as np


class MPPIController:
    """
    Model Predictive Path Integral controller using SkyJEPA world model.

    Args:
        model: Trained SkyJEPA model
        state_mean, state_std: Normalization statistics
        horizon: MPC planning horizon (default 20 steps = 1s)
        num_samples: K, number of action sequence samples (default 200)
        temperature: λ, temperature for importance weighting (default 1.0)
        noise_std: σ, exploration noise standard deviation (default 0.5)
        action_dim: dimension of action space (default 4: f1,f2,f3,f4)
        state_dim: dimension of state space (default 9)
        dt: timestep in seconds (default 0.05)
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

        # Mean action sequence (initialized to hover thrust)
        self.action_mean = None  # will be initialized on first control call

        # Cost history for debugging
        self.cost_history = []

    def _init_action_mean(self, batch_size=1):
        """Initialize mean action sequence to hover thrust."""
        # Hover: each motor provides mg/4 ≈ 3.19N for 1.3kg quadrotor
        hover_thrust = 1.3 * 9.81 / 4.0  # ~3.19 N per motor
        mean = torch.full(
            (batch_size, self.horizon, self.action_dim),
            hover_thrust,
            device=self.device,
        )
        return mean

    def _sample_actions(self, mean, std):
        """
        Sample K action sequences around mean.

        Args:
            mean: (batch, horizon, action_dim) current mean sequence
            std: scalar noise standard deviation

        Returns:
            actions: (K, batch, horizon, action_dim) sampled sequences
        """
        K = self.num_samples
        noise = torch.randn(K, *mean.shape, device=self.device) * std
        actions = mean.unsqueeze(0) + noise
        # Clamp actions to physically meaningful range [0, 20]
        actions = torch.clamp(actions, 0.0, 20.0)
        return actions

    def _rollout(self, state_history, action_history, action_seq):
        """
        Roll out the world model with a given action sequence.

        Args:
            state_history: (batch, H, state_dim) past states
            action_history: (batch, H, action_dim) past actions
            action_seq: (K, batch, horizon, action_dim) future actions to evaluate

        Returns:
            pred_states: (K, batch, horizon, state_dim) predicted future states
        """
        K, batch, T, _ = action_seq.shape
        H = state_history.shape[1]

        # Expand history for K samples
        state_history_exp = state_history.unsqueeze(0).expand(K, -1, -1, -1)
        action_history_exp = action_history.unsqueeze(0).expand(K, -1, -1, -1)

        # Merge K and batch dims for model forward
        state_history_merged = state_history_exp.reshape(K * batch, H, self.state_dim)
        action_history_merged = action_history_exp.reshape(K * batch, H, self.action_dim)

        # Build full action sequence: history + future
        action_full_merged = torch.cat([
            action_history_merged,
            action_seq.reshape(K * batch, T, self.action_dim),
        ], dim=1)

        # Build full state sequence: history + dummy future (will be predicted)
        state_full_merged = torch.cat([
            state_history_merged,
            torch.zeros(K * batch, T, self.state_dim, device=self.device),
        ], dim=1)

        # Normalize for model input
        state_full_norm = (state_full_merged - self.state_mean) / self.state_std
        action_full_norm = action_full_merged / 10.0

        # Forward through SkyJEPA
        with torch.no_grad():
            pred_norm = self.model(state_full_norm, action_full_norm)
            pred = pred_norm * self.state_std + self.state_mean

        # Reshape back to (K, batch, T, state_dim)
        pred_states = pred.reshape(K, batch, T, self.state_dim)
        return pred_states

    def _compute_cost(self, states, ref_trajectory, actions, Q, R):
        """
        Compute cost for a trajectory rollout.

        S = Σ_t (x_t - x_ref)^T Q (x_t - x_ref) + u_t^T R u_t

        Args:
            states: (K, batch, T, state_dim) predicted states
            ref_trajectory: (batch, T, state_dim) desired reference
            actions: (K, batch, T, action_dim) action sequences
            Q: (state_dim,) state cost weights
            R: (action_dim,) action cost weights

        Returns:
            costs: (K, batch) total cost per sample
        """
        K, batch, T, _ = states.shape

        # State tracking error
        state_error = states - ref_trajectory.unsqueeze(0)  # (K, B, T, S)
        state_cost = (state_error ** 2) * Q.view(1, 1, 1, -1)  # broadcast
        state_cost = state_cost.sum(dim=-1).sum(dim=-1)  # (K, B)

        # Control effort
        action_cost = (actions ** 2) * R.view(1, 1, 1, -1)
        action_cost = action_cost.sum(dim=-1).sum(dim=-1)  # (K, B)

        total_cost = state_cost + action_cost
        return total_cost

    def control(self, state_history, action_history, ref_trajectory,
                Q=None, R=None, noise_std=None):
        """
        Compute optimal action using MPPI.

        Args:
            state_history: (batch, H, 9) past state trajectory
            action_history: (batch, H, 4) past action trajectory
            ref_trajectory: (batch, T, 9) desired future trajectory
            Q: state cost diagonal (default: position=10, vel=1, att=0.5)
            R: action cost diagonal (default: 0.01)
            noise_std: override exploration noise (default: self.noise_std)

        Returns:
            optimal_action: (batch, action_dim) action to execute now
            info: dict with debug information
        """
        batch = state_history.shape[0]
        T = min(self.horizon, ref_trajectory.shape[1])
        std = noise_std if noise_std is not None else self.noise_std

        # Default cost weights
        if Q is None:
            Q = torch.tensor([10.0, 10.0, 10.0,  # position
                              1.0, 1.0, 1.0,      # velocity
                              0.5, 0.5, 0.5],     # attitude
                             device=self.device)
        if R is None:
            R = torch.tensor([0.01, 0.01, 0.01, 0.01], device=self.device)

        # Initialize or update mean action sequence
        if self.action_mean is None or self.action_mean.shape[0] != batch:
            self.action_mean = self._init_action_mean(batch)
        else:
            # Shift mean sequence (receding horizon): drop first action, append copy of last
            self.action_mean = torch.cat([
                self.action_mean[:, 1:, :],
                self.action_mean[:, -1:, :],
            ], dim=1)

        # Ensure horizon matches
        if self.action_mean.shape[1] != T:
            self.action_mean = self._init_action_mean(batch)

        # 1. Sample K action sequences
        action_samples = self._sample_actions(self.action_mean, std)

        # 2. Roll out each sequence through the world model
        pred_states = self._rollout(state_history, action_history, action_samples)

        # 3. Compute costs
        ref = ref_trajectory[:, :T, :].to(self.device)
        costs = self._compute_cost(pred_states[:, :, :T, :], ref,
                                    action_samples[:, :, :T, :], Q, R)

        # 4. Compute importance weights
        min_cost = costs.min(dim=0, keepdim=True)[0]  # (1, B)
        exp_costs = torch.exp(-(costs - min_cost) / self.temperature)  # (K, B)
        weights = exp_costs / (exp_costs.sum(dim=0, keepdim=True) + 1e-8)  # (K, B)

        # 5. Update mean action sequence
        weights_expanded = weights.unsqueeze(-1).unsqueeze(-1)  # (K, B, 1, 1)
        self.action_mean = (weights_expanded * action_samples).sum(dim=0)  # (B, T, A)

        # 6. Extract first action to execute
        optimal_action = self.action_mean[:, 0, :]  # (B, A)

        # Store debug info
        self.cost_history.append(min_cost.mean().item())

        info = {
            'action_mean': self.action_mean.clone(),
            'min_cost': min_cost.mean().item(),
            'mean_cost': costs.mean().item(),
            'weights_entropy': -(weights * torch.log(weights + 1e-8)).sum(dim=0).mean().item(),
        }

        return optimal_action, info

    def reset(self):
        """Reset the controller state (action mean sequence)."""
        self.action_mean = None
        self.cost_history = []


def test_mppi():
    """Quick test of MPPI controller with random model."""
    print("Testing MPPI controller...")

    # Create a dummy model that just outputs the input state as prediction
    class DummyModel(torch.nn.Module):
        def forward(self, state_full, action_full):
            H = 10
            # Just return last state repeated
            x_last = state_full[:, H-1:H, :9]
            return x_last.repeat(1, 20, 1)

    dummy = DummyModel()
    controller = MPPIController(
        dummy,
        horizon=20,
        num_samples=50,  # smaller for test
        temperature=0.5,
        noise_std=0.3,
    )

    # Dummy history
    state_hist = torch.zeros(1, 10, 9)
    action_hist = torch.ones(1, 10, 4) * 3.19  # hover
    ref_traj = torch.zeros(1, 20, 9)
    ref_traj[0, :, 2] = 3.0  # desired altitude

    action, info = controller.control(state_hist, action_hist, ref_traj)
    print(f"  Optimal action: {action}")
    print(f"  Min cost: {info['min_cost']:.4f}")
    print(f"  Mean cost: {info['mean_cost']:.4f}")
    print(f"  Weights entropy: {info['weights_entropy']:.4f}")
    print("MPPI test passed!")


if __name__ == "__main__":
    test_mppi()
