
import torch
from model.embeddings import TokenEmbedding
from model.positional_embedding import PositionalEmbedding
from model.attention import MultiHeadAttention

# Configuration
vocab_size = 84
embedding_dim = 384
num_heads = 6

# Input
token_ids = torch.tensor([[2, 3, 72]])

# Embeddings
token_layer = TokenEmbedding(vocab_size, embedding_dim)
position_layer = PositionalEmbedding(256, embedding_dim)

x = token_layer(token_ids)
x = position_layer(x)

# Multi-head attention
attention = MultiHeadAttention(
    embedding_dim,
    num_heads
)

output, weights = attention(x)

print("Input Shape:", x.shape)
print("Output Shape:", output.shape)
print("Attention Weights:", weights.shape)

print("Number of Heads:", num_heads)
print("Head Dimension:", embedding_dim // num_heads)

print(
    "Total Parameters:",
    sum(p.numel() for p in attention.parameters())
)
