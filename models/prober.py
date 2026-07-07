import torch
import torch.nn as nn



class StateProber(nn.Module):

    def __init__(
            self,
            latent_dim=24,
            hidden_dim=64,
            state_dim=9
    ):

        super().__init__()


        self.network = nn.Sequential(

            nn.Linear(
                latent_dim,
                hidden_dim
            ),

            nn.ReLU(),


            nn.Linear(
                hidden_dim,
                state_dim
            )

        )



    def forward(self,z):

        """
        z:

        batch,time,latent

        例如:
        (64,20,24)

        """


        state = self.network(z)


        return state