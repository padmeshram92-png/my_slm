
import torch

from model.embeddings import TokenEmbedding
from model.positional_embedding import PositionalEmbedding
from model.attention import SelfAttention


# Configuration
vocab_size = 84
embedding_dim = 384
max_seq_len = 256

# Input
token_ids = torch.tensor([[2, 3, 72]])

# Token embedding
token_layer = TokenEmbedding(vocab_size, embedding_dim)
token_vectors = token_layer(token_ids)

# Positional embedding
position_layer = PositionalEmbedding(
    max_seq_len,
    embedding_dim
)

input_vectors = position_layer(token_vectors)

# Self-Attention
attention_layer = SelfAttention(embedding_dim)

output, weights = attention_layer(input_vectors)

# Results
print("Input Shape:", input_vectors.shape)
print("Attention Output Shape:", output.shape)
print("Attention Weights Shape:", weights.shape)

print("\nAttention Weights:")
print(weights)

print("\nTotal Attention Parameters:",
      sum(p.numel() for p in attention_layer.parameters()))
