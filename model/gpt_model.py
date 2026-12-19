
import torch
import torch.nn as nn

from model.embeddings import TokenEmbedding
from model.positional_embedding import PositionalEmbedding
from model.transformer_block import TransformerBlock
from model.layer_norm import LayerNorm


class GPTModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=384,
        num_heads=6,
        num_layers=6,
        max_seq_len=256
    ):
        super().__init__()

        self.token_embedding = TokenEmbedding(
            vocab_size, embedding_dim
        )

        self.position_embedding = PositionalEmbedding(
            max_seq_len, embedding_dim
        )

        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads)
            for _ in range(num_layers)
        ])

        self.final_norm = LayerNorm(embedding_dim)

        self.output_head = nn.Linear(
            embedding_dim, vocab_size
        )

    def forward(self, token_ids, return_attention=False):

        batch_size, seq_length = token_ids.shape

        if seq_length > self.position_embedding.position_embedding.num_embeddings:
            raise ValueError(
                "Input sequence exceeds maximum context length"
            )

        x = self.token_embedding(token_ids)

        x = self.position_embedding(x)

        attention_weights = [] if return_attention else None

        for block in self.transformer_blocks:

            x, weights = block(
                x,
                return_attention=return_attention
            )

            if return_attention:
                attention_weights.append(weights)

        x = self.final_norm(x)

        logits = self.output_head(x)

        return logits, attention_weights
