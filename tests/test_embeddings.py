
import json
import torch

from model.embeddings import TokenEmbedding


# 1. Load vocabulary size
with open("tokenizer/tokenizer.json", "r") as file:
    tokenizer_data = json.load(file)

vocab_size = len(tokenizer_data["vocabulary"])

# 2. Model configuration
embedding_dim = 384

# 3. Create embedding layer
embedding_layer = TokenEmbedding(
    vocab_size,
    embedding_dim
)

# 4. Input token IDs
token_ids = torch.tensor([[2, 3, 72]])

# 5. Generate embeddings
output = embedding_layer(token_ids)

# 6. Display results
print("Input IDs:", token_ids)
print("Input Shape:", token_ids.shape)

print("Embedding Output Shape:", output.shape)

print("First Token Vector:")
print(output[0, 0])

print("Total Embedding Parameters:",
      sum(p.numel() for p in embedding_layer.parameters()))
