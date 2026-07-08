"""
SkyJEPA：基于JEPA的四旋翼潜空间动力学模型。阶段一训练潜变量预测，阶段二训练prober映射到状态。
"""

import torch
import torch.nn as nn
import numpy as np

from models.encoder import TCNEncoder, ActionEncoder
from models.predictor import GRUPredictor
from models.prober import PhysicsProber, dki_integrate
from models.sigreg import SIGReg


class SkyJEPA(nn.Module):
    """SkyJEPA 四旋翼世界模型。"""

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

        # 状态编码器：H×9 → 24
        self.state_encoder = TCNEncoder(
            input_dim=state_dim,
            channels=(8, 8, 16),
            latent_dim=latent_dim,
        )

        # 动作编码器：H×4 → 24
        self.action_encoder = ActionEncoder(
            input_dim=action_dim,
            channels=(4, 4, 8),
            latent_dim=latent_dim,
        )

        # 潜空间递归自回归预测器
        self.predictor = GRUPredictor(
            latent_dim=latent_dim,
            hidden_dim=predictor_hidden_dim,
        )

        # Prober：潜变量 → 状态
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

        # SIGReg 模块，仅阶段一使用
        self.sigreg = SIGReg(latent_dim=latent_dim, n_directions=17)
        self._sigreg_weight = 0.02

    @property
    def sigreg_weight(self):
        return self._sigreg_weight

    @sigreg_weight.setter
    def sigreg_weight(self, value):
        self._sigreg_weight = value

    def encode_state(self, state_history):
        """状态历史编码到潜变量：s_t = Enc_θ(X_t)。"""
        return self.state_encoder(state_history)

    def encode_action_window(self, action_window):
        """动作窗口编码到潜变量：z = Enc_φ(A)。"""
        return self.action_encoder(action_window)

    def forward_latent(self, state_full, action_full):
        """
        阶段一前向：潜空间动力学预测，返回预测潜变量、目标潜变量和初始状态潜变量。
        """
        H = self.history_len
        T = self.future_len
        batch = state_full.shape[0]
        device = state_full.device

        # 编码初始状态历史：X_t = [x_{t-H}, ..., x_t] → s_t
        state_history = state_full[:, :H, :]
        s_t = self.state_encoder(state_history)

        # 为每个 rollout 步编码动作窗口
        # 第 k 步：z_{t+k} = Enc_φ([a_{t-H+k}, ..., a_{t+k}])
        action_latents = []
        for k in range(T):
            a_window = action_full[:, k:k + H, :]
            z_k = self.action_encoder(a_window)
            action_latents.append(z_k)
        z_seq = torch.stack(action_latents, dim=1)

        # 递归潜变量 rollout
        s_pred = self.predictor(s_t, z_seq)

        # 计算目标潜变量（无梯度）
        # 第 k 步目标：s_{t+k+1} = Enc_θ([x_{t-H+k+1}, ..., x_{t+k+1}])
        s_target_list = []
        for k in range(T):
            target_window = state_full[:, k + 1:k + H + 1, :]
            with torch.no_grad():
                s_k_target = self.state_encoder(target_window)
            s_target_list.append(s_k_target)
        s_target = torch.stack(s_target_list, dim=1)

        return s_pred, s_target, s_t

    def forward_prober(self, s_pred, x0, motor_forces_seq, params=None):
        """
        阶段二/推理前向：冻结潜变量 rollout，通过 prober + DKI 得到状态轨迹。
        """
        if params is None:
            params = {
                'mass': 1.3,
                'J': np.diag([0.02, 0.02, 0.03]),
                'l': 0.2,
                'k_m': 0.05,
                'g': 9.81,
            }

        # 停止梯度：防止 prober 损失影响潜空间动力学
        s_pred = s_pred.detach()

        if self.use_physics_prober:
            delta_acc_trans, delta_acc_rot = self.prober(s_pred)
            states = dki_integrate(
                x0, motor_forces_seq,
                delta_acc_trans, delta_acc_rot,
                params, dt=0.05,
            )
        else:
            states = self.prober(s_pred)

        return states

    def forward(self, state_full, action_full):
        """
        完整前向：从状态和动作历史预测状态轨迹。
        """
        H = self.history_len
        T = self.future_len

        state_history = state_full[:, :H, :]
        s_t = self.state_encoder(state_history)

        action_latents = []
        for k in range(T):
            a_window = action_full[:, k:k + H, :]
            z_k = self.action_encoder(a_window)
            action_latents.append(z_k)
        z_seq = torch.stack(action_latents, dim=1)

        s_pred = self.predictor(s_t, z_seq)

        x0 = state_full[:, H - 1, :9]
        motor_forces_seq = action_full[:, H:, :]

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
        阶段一损失：JEPA 预测损失 + SIGReg 抗坍缩正则。

        L_total = L_pred + λ_sig * L_SIGReg
        返回 (total_loss, pred_loss, sigreg_loss)。
        """
        s_pred, s_target, s_t = self.forward_latent(state_full, action_full)

        pred_loss = torch.mean((s_pred - s_target) ** 2)

        sigreg_loss_pred = self.sigreg(s_pred)
        sigreg_loss_init = self.sigreg(s_t.unsqueeze(1))
        sigreg_loss = (sigreg_loss_pred + sigreg_loss_init) * 0.5

        total_loss = pred_loss + self._sigreg_weight * sigreg_loss

        return total_loss, pred_loss, sigreg_loss

    def compute_stage2_loss(self, state_full, action_full, future_state):
        """
        阶段二损失：冻结潜空间上的监督 prober 训练。
        """
        H = self.history_len
        T = self.future_len

        s_pred, _, _ = self.forward_latent(state_full, action_full)

        x0 = state_full[:, H - 1, :9]
        motor_forces_seq = action_full[:, H:, :4]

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
