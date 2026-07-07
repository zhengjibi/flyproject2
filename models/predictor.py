"""
Recursive autoregressive latent dynamics predictor.

Paper architecture (Section IV-A, V-C):
- Single-layer GRU cell with hidden_dim=24
- At each step k: ŝ_{k+1} = GRUCell([ŝ_k, z_k])
- Recursively unrolled over T steps (T=20)
- The predictor takes the initial state latent s_t and a sequence of
  action latents z_{t}, ..., z_{t+T-1}, and produces predicted future
  latents ŝ_{t+1}, ..., ŝ_{t+T}.

This is fundamentally different from the previous non-recursive version:
the predictor AUTOREGRESSIVELY feeds its own output back as the next input,
enabling true long-horizon rollout.
"""

import torch
import torch.nn as nn


class GRUPredictor(nn.Module):
    """
    Recursive autoregressive predictor with action conditioning.

    Input:
        s_t:   (batch, latent_dim)           initial state latent
        z_seq: (batch, T, latent_dim)        action latents for rollout

    Output:
        s_pred: (batch, T, latent_dim)       predicted future state latents
    """

    def __init__(self, latent_dim=24, hidden_dim=48):
        super().__init__()

        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        # LayerNorm for input stability
        self.input_norm = nn.LayerNorm(latent_dim * 2)

        # GRU cell: input = [state_latent, action_latent]
        self.gru_cell = nn.GRUCell(
            input_size=latent_dim * 2,
            hidden_size=hidden_dim,
        )
        self.output_layer = nn.Linear(hidden_dim, latent_dim)
        self.output_norm = nn.LayerNorm(latent_dim)

    def forward(self, s_t, z_seq):
        """
        Args:
            s_t:   (batch, latent_dim)       — initial state latent
            z_seq: (batch, T, latent_dim)    — action latents per rollout step
        Returns:
            s_pred: (batch, T, latent_dim)   — predicted future latents
        """
        batch_size, T, _ = z_seq.shape
        device = z_seq.device

        # Initialize GRU hidden state
        h = torch.zeros(batch_size, self.hidden_dim, device=device)

        s_current = s_t
        predictions = []

        for k in range(T):
            # Concatenate + normalize for stability
            gru_input = torch.cat([s_current, z_seq[:, k, :]], dim=-1)
            gru_input = self.input_norm(gru_input)

            # One GRU step
            h = self.gru_cell(gru_input, h)

            # Map hidden state to next latent with output norm (no tanh squashing)
            s_next = self.output_layer(h)
            s_next = self.output_norm(s_next)

            predictions.append(s_next)

            # AUTOREGRESSIVE: feed prediction back as next state input
            s_current = s_next

        # Stack along time dimension
        s_pred = torch.stack(predictions, dim=1)  # (batch, T, latent_dim)

        return s_pred
