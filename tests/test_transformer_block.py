
import torch

from model.transformer_block import TransformerBlock

embedding_dim = 384
num_heads = 6

transformer = TransformerBlock(
    embedding_dim,
    num_heads
)

x = torch.randn(1, 3, embedding_dim)

output, attention_weights = transformer(x)

print("Input Shape:", x.shape)
print("Output Shape:", output.shape)

print("Attention Weights Shape:", attention_weights.shape)

total_parameters = sum(
    p.numel() for p in transformer.parameters()
)

print("Total Parameters:", total_parameters)
