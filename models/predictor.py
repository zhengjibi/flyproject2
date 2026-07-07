import torch
import torch.nn as nn



class GRUPredictor(nn.Module):

    def __init__(
            self,
            latent_dim=24,
            hidden_dim=64,
            future_length=20
    ):

        super().__init__()


        self.future_length = future_length


        self.gru = nn.GRU(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )


        self.output_layer = nn.Linear(
            hidden_dim,
            latent_dim
        )



    def forward(self,z):

        """
        z:
        batch, latent_dim

        例如:
        (64,24)
        """


        # GRU需要序列输入:
        # batch,time,feature


        z = z.unsqueeze(1)


        # 复制当前latent作为起始序列

        z = z.repeat(
            1,
            self.future_length,
            1
        )


        out,_ = self.gru(z)


        future_z = self.output_layer(out)


        return future_z