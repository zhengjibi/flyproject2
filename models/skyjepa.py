"""
SkyJEPA: JEPA-style Latent Dynamics Model for Quadrotor Control.

Complete architecture matching the paper:

Stage 1 (Latent Dynamics Training):
  - Encode state history X_t and action history windows A_{t+k}
  - Recursively unroll latent predictions: ŝ_{t+k+1} = Pred(ŝ_{t+k}, z_{t+k})
  - Train with: L_total = L_pred + λ_sig * L_SIGReg
  - L_pred ensures predictive consistency of latent rollouts
  - L_SIGReg prevents representation collapse

Stage 2 (Prober Training):
  - Freeze encoder + predictor
  - Prober maps frozen latents → residual accelerations
  - DKI integrates to metric states
  - Train with: L_prober = MSE(x̂, x_true)
"""

import torch
import torch.nn as nn
import numpy as np

from models.encoder import TCNEncoder, ActionEncoder
from models.predictor import GRUPredictor
from models.prober import PhysicsProber, dki_integrate
from models.sigreg import SIGReg


class SkyJEPA(nn.Module):
    """
    SkyJEPA world model for quadrotor dynamics.

    Args:
        state_dim:    dimension of state vector (default 9)
        action_dim:   dimension of action vector (default 4)
        latent_dim:   dimension of latent space (default 24)
        history_len:  H, number of history steps (default 10)
        future_len:   T, number of future prediction steps (default 20)
    """

    def __init__(
        self,
        state_dim=9,
        action_dim=4,
        latent_dim=24,
        history_len=10,
        future_len=20,
        use_physics_prober=True,
        predictor_hidden_dim=24,
        prober_hidden_dim=64,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.history_len = history_len
        self.future_len = future_len
        self.use_physics_prober = use_physics_prober

        # --- Encoders ---
        # State encoder: H×9 → 24
        self.state_encoder = TCNEncoder(
            input_dim=state_dim,
            channels=(8, 8, 16),
            latent_dim=latent_dim,
        )

        # Action encoder: H×4 → 24
        self.action_encoder = ActionEncoder(
            input_dim=action_dim,
            channels=(4, 4, 8),
            latent_dim=latent_dim,
        )

        # --- Latent dynamics predictor (recursive autoregressive) ---
        self.predictor = GRUPredictor(
            latent_dim=latent_dim,
            hidden_dim=predictor_hidden_dim,
        )

        # --- Prober (latent → state) ---
        if use_physics_prober:
            self.prober = PhysicsProber(
                latent_dim=latent_dim,
                hidden_dim=prober_hidden_dim,
            )
        else:
            from models.prober import SimpleProber
            self.prober = SimpleProber(
                latent_dim=latent_dim,
                hidden_dim=prober_hidden_dim,
                state_dim=state_dim,
            )

        # --- SIGReg module (used only in Stage 1) ---
        self.sigreg = SIGReg(latent_dim=latent_dim, n_directions=17)
        self._sigreg_weight = 0.02  # λ_sig from paper

    @property
    def sigreg_weight(self):
        return self._sigreg_weight

    @sigreg_weight.setter
    def sigreg_weight(self, value):
        self._sigreg_weight = value

    def encode_state(self, state_history):
        """Encode state history to latent s_t = Enc_θ(X_t)."""
        return self.state_encoder(state_history)

    def encode_action_window(self, action_window):
        """Encode action history window to latent z = Enc_φ(A)."""
        return self.action_encoder(action_window)

    def forward_latent(self, state_full, action_full):
        """
        Stage 1 forward: latent dynamics prediction.

        Given full state and action sequences, computes the recursive
        latent rollout and target latents for JEPA-style training.

        Args:
            state_full:  (batch, H+T, 9)  states from t-H to t+T-1
            action_full: (batch, H+T, 4)  actions from t-H to t+T-1

        Returns:
            s_pred:   (batch, T, latent_dim)  predicted future latents
            s_target: (batch, T, latent_dim)  target (encoded) future latents
            s_t:      (batch, latent_dim)     initial state latent (for SIGReg)
        """
        H = self.history_len
        T = self.future_len
        batch = state_full.shape[0]
        device = state_full.device

        # --- Encode initial state history ---
        # X_t = [x_{t-H}, ..., x_t] → s_t
        state_history = state_full[:, :H, :]  # (batch, H, 9)
        s_t = self.state_encoder(state_history)  # (batch, latent_dim)

        # --- Encode action windows for each rollout step ---
        # For rollout step k (0 to T-1):
        #   z_{t+k} = Enc_φ([a_{t-H+k}, ..., a_{t+k}])
        action_latents = []
        for k in range(T):
            a_window = action_full[:, k:k + H, :]  # (batch, H, 4)
            z_k = self.action_encoder(a_window)     # (batch, latent_dim)
            action_latents.append(z_k)
        z_seq = torch.stack(action_latents, dim=1)  # (batch, T, latent_dim)

        # --- Recursive latent rollout ---
        s_pred = self.predictor(s_t, z_seq)  # (batch, T, latent_dim)

        # --- Compute target latents ---
        # Target for step k: s_{t+k+1} = Enc_θ([x_{t-H+k+1}, ..., x_{t+k+1}])
        # = Enc_θ(state_full[:, k+1:k+H+1, :])
        s_target_list = []
        for k in range(T):
            target_window = state_full[:, k + 1:k + H + 1, :]  # (batch, H, 9)
            with torch.no_grad():
                s_k_target = self.state_encoder(target_window)
            s_target_list.append(s_k_target)
        s_target = torch.stack(s_target_list, dim=1)  # (batch, T, latent_dim)

        return s_pred, s_target, s_t

    def forward_prober(self, s_pred, x0, motor_forces_seq, params=None):
        """
        Stage 2 / Inference forward: latent rollout → state trajectory.

        Uses stop-gradient on latent predictions, then applies the prober
        and DKI to produce physically grounded state predictions.

        Args:
            s_pred:           (batch, T, latent_dim)  frozen latent rollout
            x0:               (batch, 9)              initial state x_t
            motor_forces_seq: (batch, T, 4)           future motor forces
            params:           dict | None              quadrotor parameters

        Returns:
            states: (batch, T, 9)  predicted state trajectory
        """
        if params is None:
            params = {
                'mass': 1.3,
                'J': np.diag([0.02, 0.02, 0.03]),
                'l': 0.2,
                'k_m': 0.05,
                'g': 9.81,
            }

        # Stop gradient: prevent prober loss from affecting latent dynamics
        s_pred = s_pred.detach()

        if self.use_physics_prober:
            # Physics-Inspired Prober: latent → residual accelerations
            delta_acc_trans, delta_acc_rot = self.prober(s_pred)
            # DKI integration with nominal dynamics
            states = dki_integrate(
                x0, motor_forces_seq,
                delta_acc_trans, delta_acc_rot,
                params, dt=0.05,
            )
        else:
            # Simple prober: latent → direct state prediction
            states = self.prober(s_pred)

        return states

    def forward(self, state_full, action_full):
        """
        Full forward pass (used for inference/evaluation).

        Returns predicted state trajectory from state and action history.
        """
        H = self.history_len
        T = self.future_len

        # 1. Encode initial state history
        state_history = state_full[:, :H, :]
        s_t = self.state_encoder(state_history)

        # 2. Encode action windows for each rollout step
        action_latents = []
        for k in range(T):
            a_window = action_full[:, k:k + H, :]
            z_k = self.action_encoder(a_window)
            action_latents.append(z_k)
        z_seq = torch.stack(action_latents, dim=1)

        # 3. Recursive latent rollout
        s_pred = self.predictor(s_t, z_seq)

        # 4. State prediction
        x0 = state_full[:, H - 1, :9]  # last history state as initial condition
        motor_forces_seq = action_full[:, H:, :]  # future actions

        if self.use_physics_prober:
            delta_acc_trans, delta_acc_rot = self.prober(s_pred)
            params = {
                'mass': 1.3,
                'J': np.diag([0.02, 0.02, 0.03]),
                'l': 0.2,
                'k_m': 0.05,
                'g': 9.81,
            }
            states = dki_integrate(
                x0, motor_forces_seq,
                delta_acc_trans, delta_acc_rot,
                params, dt=0.05,
            )
        else:
            states = self.prober(s_pred)

        return states

    def compute_stage1_loss(self, state_full, action_full):
        """
        Stage 1 loss: JEPA prediction loss + SIGReg anti-collapse.

        L_total = L_pred + λ_sig * L_SIGReg
        L_pred  = (1/T) * Σ_k ||ŝ_{t+k} - s_{t+k}||²

        Returns:
            total_loss, pred_loss, sigreg_loss
        """
        s_pred, s_target, s_t = self.forward_latent(state_full, action_full)

        # Prediction loss: MSE in latent space over the full rollout horizon
        pred_loss = torch.mean((s_pred - s_target) ** 2)

        # SIGReg anti-collapse: encourage latent to be isotropic Gaussian
        # Apply to both predicted and initial latents
        sigreg_loss_pred = self.sigreg(s_pred)      # on rollout latents
        sigreg_loss_init = self.sigreg(s_t.unsqueeze(1))  # on initial latent
        sigreg_loss = (sigreg_loss_pred + sigreg_loss_init) * 0.5

        total_loss = pred_loss + self._sigreg_weight * sigreg_loss

        return total_loss, pred_loss, sigreg_loss

    def compute_stage2_loss(self, state_full, action_full, future_state):
        """
        Stage 2 loss: supervised prober training on frozen latents.

        Args:
            state_full:  (batch, H+T, 9)
            action_full: (batch, H+T, 4)
            future_state: (batch, T, 9) ground-truth future states

        Returns:
            prober_loss: MSE between predicted and true states
        """
        H = self.history_len
        T = self.future_len

        # Get latent rollout (with stop-gradient internally)
        s_pred, _, _ = self.forward_latent(state_full, action_full)

        # Initial state for integration
        x0 = state_full[:, H - 1, :9]

        # Future motor forces for nominal dynamics
        motor_forces_seq = action_full[:, H:, :4]

        # Prober forward with stop-grad on latents
        s_pred_detached = s_pred.detach()

        if self.use_physics_prober:
            delta_acc_trans, delta_acc_rot = self.prober(s_pred_detached)
            params = {
                'mass': 1.3,
                'J': np.diag([0.02, 0.02, 0.03]),
                'l': 0.2,
                'k_m': 0.05,
                'g': 9.81,
            }
            pred_states = dki_integrate(
                x0, motor_forces_seq,
                delta_acc_trans, delta_acc_rot,
                params, dt=0.05,
            )
        else:
            pred_states = self.prober(s_pred_detached)

        prober_loss = torch.mean((pred_states - future_state) ** 2)
        return prober_loss
