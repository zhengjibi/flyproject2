import torch

from predictor import GRUPredictor



model = GRUPredictor()



z = torch.randn(
    64,
    24
)



future_z = model(z)



print("input latent:")
print(z.shape)


print("future latent:")
print(future_z.shape)