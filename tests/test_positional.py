
import torch

from model.embeddings import TokenEmbedding
from model.positional_embedding import PositionalEmbedding


vocab_size = 84
embedding_dim = 384
max_seq_len = 256

# Create layers
token_layer = TokenEmbedding(vocab_size, embedding_dim)

position_layer = PositionalEmbedding(
    max_seq_len,
    embedding_dim
)

# Input token IDs
token_ids = torch.tensor([[2, 3, 72]])

# Token embeddings
token_vectors = token_layer(token_ids)

# Add positional information
final_vectors = position_layer(token_vectors)

print("Token Embedding Shape:", token_vectors.shape)

print("Final Embedding Shape:", final_vectors.shape)
