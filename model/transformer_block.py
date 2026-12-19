
import torch.nn as nn

from model.attention import MultiHeadAttention
from model.feed_forward import FeedForward
from model.layer_norm import LayerNorm


class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        self.norm1 = LayerNorm(embedding_dim)

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads
        )

        self.norm2 = LayerNorm(embedding_dim)

        self.feed_forward = FeedForward(embedding_dim)

    def forward(self, x, return_attention=False):

        normalized = self.norm1(x)

        attention_output, attention_weights = self.attention(
            normalized,
            return_attention=return_attention
        )

        x = x + attention_output

        normalized = self.norm2(x)

        ff_output = self.feed_forward(normalized)

        x = x + ff_output

        return x, attention_weights
