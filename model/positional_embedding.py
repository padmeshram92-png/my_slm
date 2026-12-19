
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):

    def __init__(self, max_seq_len, embedding_dim):

        super().__init__()

        self.position_embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=embedding_dim
        )

    def forward(self, token_embeddings):

        batch_size, seq_length, embedding_dim = token_embeddings.shape

        positions = torch.arange(
            seq_length,
            device=token_embeddings.device
        )

        position_vectors = self.position_embedding(positions)

        return token_embeddings + position_vectors
