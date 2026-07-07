import torch

from encoder import TCNEncoder



model = TCNEncoder()



x = torch.randn(
    64,
    10,
    9
)



z = model(x)



print("input:")
print(x.shape)


print("latent:")
print(z.shape)