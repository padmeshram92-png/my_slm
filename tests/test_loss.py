
import torch

from training.loss import LanguageModelLoss

batch_size = 2
sequence_length = 32
vocab_size = 84

# Random model predictions
logits = torch.randn(
    batch_size,
    sequence_length,
    vocab_size
)

# Random target token IDs
targets = torch.randint(
    0,
    vocab_size,
    (batch_size, sequence_length)
)

# Initialize loss
loss_function = LanguageModelLoss()

# Calculate loss
loss = loss_function(logits, targets)

print("Logits Shape:", logits.shape)
print("Targets Shape:", targets.shape)
print("Cross Entropy Loss:", loss.item())
