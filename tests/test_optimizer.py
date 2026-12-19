
import torch

from model.gpt_model import GPTModel
from training.optimizer import create_optimizer

model = GPTModel(
    vocab_size=84,
    embedding_dim=384,
    num_heads=6,
    num_layers=6,
    max_seq_len=256
)

optimizer = create_optimizer(model)

print("Optimizer:", type(optimizer).__name__)
print("Learning Rate:", optimizer.param_groups[0]["lr"])
print("Weight Decay:", optimizer.param_groups[0]["weight_decay"])
