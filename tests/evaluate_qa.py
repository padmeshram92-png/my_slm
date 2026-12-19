
import json
import torch

from model.gpt_model import GPTModel
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.generate import generate_text


TOKENIZER_PATH = "tokenizer/tokenizer.json"
CHECKPOINT_PATH = "checkpoints/mypersonal_slm_qa_checkpoint.pth"

tokenizer = BPETokenizer(TOKENIZER_PATH)

with open(TOKENIZER_PATH, "r", encoding="utf-8") as file:
    vocab_size = len(json.load(file)["vocabulary"])

model = GPTModel(
    vocab_size=vocab_size,
    embedding_dim=384,
    num_heads=6,
    num_layers=6,
    max_seq_len=256
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

questions = [
    "question what is python? answer",
    "question what is machine learning? answer",
    "question what is a dataset? answer",
    "question what is deep learning? answer",
    "question what is a transformer? answer",
]

for question in questions:

    result = generate_text(
        model,
        tokenizer,
        question,
        max_new_tokens=40,
        temperature=0.1,
        top_k=1
    )

    print("\n" + "=" * 50)
    print("QUESTION:", question)
    print("ANSWER:", result[len(question):].strip())
