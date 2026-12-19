
import torch

from model.gpt_model import GPTModel

VOCAB_SIZE = 108

model = GPTModel(
    vocab_size=VOCAB_SIZE,
    embedding_dim=384,
    num_heads=6,
    num_layers=6,
    max_seq_len=256
)

x = torch.randint(0, VOCAB_SIZE, (2, 32))

# Normal training forward pass
logits, weights = model(x)

print("Logits shape:", logits.shape)
print("Attention weights:", weights)

# Attention visualization mode
logits, weights = model(x, return_attention=True)

print("Visualization logits:", logits.shape)
print("Number of attention maps:", len(weights))
print("Attention map shape:", weights[0].shape)

print("Total parameters:",
      sum(p.numel() for p in model.parameters()))

print("All tests completed!")
