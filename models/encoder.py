import torch
import torch.nn as nn



class TCNEncoder(nn.Module):

    def __init__(
            self,
            input_dim=9,
            hidden_dim=64,
            latent_dim=24
    ):

        super().__init__()


        self.network = nn.Sequential(

            nn.Conv1d(
                in_channels=input_dim,
                out_channels=hidden_dim,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),


            nn.Conv1d(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU()

        )


        self.fc = nn.Linear(
            hidden_dim,
            latent_dim
        )



    def forward(self,x):

        # x:
        # batch,time,state
        #
        # (64,10,9)


        # Conv1d需要:
        # batch,channel,time

        x = x.permute(
            0,
            2,
            1
        )


        x = self.network(x)


        # 时间维平均

        x = torch.mean(
            x,
            dim=2
        )


        z = self.fc(x)


        return z