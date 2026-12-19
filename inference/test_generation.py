
import torch

from model.gpt_model import GPTModel
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.generate import generate_text


# Configuration
VOCAB_SIZE = 108
CHECKPOINT_PATH = "checkpoints/mypersonal_slm_v2_checkpoint.pth"
TOKENIZER_PATH = "tokenizer/tokenizer.json"

device = torch.device("cpu")

# Load tokenizer
tokenizer = BPETokenizer(TOKENIZER_PATH)

# Create model
model = GPTModel(
    vocab_size=VOCAB_SIZE,
    embedding_dim=384,
    num_heads=6,
    num_layers=6,
    max_seq_len=256
)

# Load trained checkpoint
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

print("MyPersonalSLM loaded successfully!")

# Generate text
prompt = "Artificial intelligence"

generated_text = generate_text(
    model=model,
    tokenizer=tokenizer,
    prompt=prompt,
    max_new_tokens=30,
    temperature=0.8,
    top_k=10
)

print("\nGenerated Text:")
print(generated_text)
