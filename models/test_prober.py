import torch

from prober import StateProber



model = StateProber()



future_z = torch.randn(
    64,
    20,
    24
)



future_state = model(future_z)



print("latent:")
print(future_z.shape)


print("state:")
print(future_state.shape)