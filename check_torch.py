
import torch

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

print(
    "Device:",
    "CUDA" if torch.cuda.is_available() else "CPU"
)
