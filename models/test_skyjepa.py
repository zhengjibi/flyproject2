import torch

from skyjepa import SkyJEPA



model = SkyJEPA()



x = torch.randn(
    64,
    10,
    9
)



y = model(x)



print("input:")
print(x.shape)


print("prediction:")
print(y.shape)