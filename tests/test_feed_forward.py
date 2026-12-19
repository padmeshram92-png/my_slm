
import torch

from model.feed_forward import FeedForward

# Configuration
embedding_dim = 384

# Create network
ffn = FeedForward(embedding_dim)

# Input tensor
x = torch.randn(1, 3, embedding_dim)

# Forward pass
output = ffn(x)

print("Input Shape:", x.shape)
print("Output Shape:", output.shape)

print(
    "Total Parameters:",
    sum(p.numel() for p in ffn.parameters())
)
