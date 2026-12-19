
import torch

from model.layer_norm import LayerNorm

embedding_dim = 384

layer_norm = LayerNorm(embedding_dim)

x = torch.randn(1, 3, embedding_dim)

output = layer_norm(x)

print("Input Shape:", x.shape)
print("Output Shape:", output.shape)

print(
    "Mean:",
    output.mean(dim=-1)
)

print(
    "Variance:",
    output.var(dim=-1, unbiased=False)
)

print(
    "Total Parameters:",
    sum(p.numel() for p in layer_norm.parameters())
)
