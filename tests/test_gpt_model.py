
import json
import torch

from model.gpt_model import GPTModel


# Load tokenizer vocabulary size
with open("tokenizer/tokenizer.json", "r", encoding="utf-8") as file:
    tokenizer_data = json.load(file)

vocab_size = len(tokenizer_data["vocabulary"])


# Model configuration
model = GPTModel(
    vocab_size=vocab_size,
    embedding_dim=384,
    num_heads=6,
    num_layers=6,
    max_seq_len=256
)


# Sample input
token_ids = torch.randint(
    0,
    vocab_size,
    (1, 3)
)


# Forward pass
logits, attention_weights = model(token_ids)


# Results
print("Input Shape:", token_ids.shape)
print("Logits Shape:", logits.shape)

print("Number of Transformer Blocks:",
      len(model.transformer_blocks))

print("Attention Weights:", len(attention_weights))

print(
    "Total Parameters:",
    sum(p.numel() for p in model.parameters())
)
