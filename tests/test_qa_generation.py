
import json
import torch

from model.gpt_model import GPTModel
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.generate import generate_text


ROOT = "."

TOKENIZER_PATH = f"{ROOT}/tokenizer/tokenizer.json"

CHECKPOINT_PATH = (
    f"{ROOT}/checkpoints/mypersonal_slm_qa_checkpoint.pth"
)

device = torch.device("cpu")

# Load tokenizer
tokenizer = BPETokenizer(TOKENIZER_PATH)

# Get vocabulary size
with open(TOKENIZER_PATH, "r", encoding="utf-8") as file:
    tokenizer_data = json.load(file)

vocab_size = len(tokenizer_data["vocabulary"])

# Create model
model = GPTModel(
    vocab_size=vocab_size,
    embedding_dim=384,
    num_heads=6,
    num_layers=6,
    max_seq_len=256
)

# Load QA checkpoint
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(device)
model.eval()

print("QA Model Loaded Successfully!")

# Ask a question
prompt = "question what is a dataset? answer"

result = generate_text(
    model=model,
    tokenizer=tokenizer,
    prompt=prompt,
    max_new_tokens=40,
    temperature=0.8,
    top_k=10
)

print("\nQuestion:", prompt)
print("\nModel Response:")
print(result)
