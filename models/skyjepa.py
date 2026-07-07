import torch
import torch.nn as nn

from models.encoder import TCNEncoder
from models.predictor import GRUPredictor
from models.prober import StateProber



class SkyJEPA(nn.Module):

    def __init__(
            self,
            state_dim=9,
            latent_dim=24,
            future_length=20
    ):

        super().__init__()


        self.encoder = TCNEncoder(
            input_dim=state_dim,
            latent_dim=latent_dim
        )


        self.predictor = GRUPredictor(
            latent_dim=latent_dim,
            future_length=future_length
        )


        self.prober = StateProber(
            latent_dim=latent_dim,
            state_dim=state_dim
        )



    def forward(self,x):

        """
        x:

        batch,time,state

        example:
        (64,10,9)

        """


        # 历史状态编码

        z = self.encoder(x)


        # 预测未来latent

        future_z = self.predictor(z)


        # latent恢复状态

        future_state = self.prober(
            future_z
        )


        return future_state