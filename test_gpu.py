import torch

print("PyTorch version:")
print(torch.__version__)

print("GPU available:")
print(torch.cuda.is_available())

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

print("SkyJEPA environment works!")