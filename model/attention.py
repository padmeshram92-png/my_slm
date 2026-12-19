
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.output = nn.Linear(embedding_dim, embedding_dim)

        self.scale = math.sqrt(self.head_dim)

    def forward(self, x, return_attention=False):

        batch_size, seq_length, embedding_dim = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        if return_attention:

            scores = torch.matmul(
                Q, K.transpose(-2, -1)
            ) / self.scale

            mask = torch.triu(
                torch.ones(
                    seq_length,
                    seq_length,
                    device=x.device,
                    dtype=torch.bool
                ),
                diagonal=1
            )

            scores = scores.masked_fill(mask, float("-inf"))

            weights = torch.softmax(scores, dim=-1)

            context = torch.matmul(weights, V)

        else:

            context = F.scaled_dot_product_attention(
                Q,
                K,
                V,
                is_causal=True
            )

            weights = None

        context = context.transpose(1, 2).contiguous()

        context = context.view(
            batch_size,
            seq_length,
            embedding_dim
        )

        output = self.output(context)

        return output, weights
