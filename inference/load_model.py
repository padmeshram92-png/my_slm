"""Load a MyPersonalSLM v2 checkpoint that matches the current tokenizer."""

import json
import sys
from pathlib import Path

import torch

# Support direct execution with `python inference/load_model.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.gpt_model import GPTModel


TOKENIZER_PATH = PROJECT_ROOT / "tokenizer" / "tokenizer.json"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "mypersonal_slm_v2_checkpoint.pth"
MODEL_CONFIG = {
    "embedding_dim": 384,
    "num_heads": 6,
    "num_layers": 6,
    "max_seq_len": 256,
}


def load_model(checkpoint_path=CHECKPOINT_PATH, tokenizer_path=TOKENIZER_PATH):
    """Return an evaluation-mode model and its validated checkpoint metadata."""
    with Path(tokenizer_path).open("r", encoding="utf-8") as file:
        tokenizer_data = json.load(file)
    vocab_size = len(tokenizer_data["vocabulary"])

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Compatible v2 checkpoint not found: {checkpoint_path}. "
            "Train the current tokenizer/model first."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("vocab_size") != vocab_size:
        raise ValueError(
            f"Checkpoint vocabulary size is {checkpoint.get('vocab_size')}; "
            f"current tokenizer vocabulary size is {vocab_size}."
        )
    if checkpoint.get("model_config") != MODEL_CONFIG:
        raise ValueError(
            "Checkpoint model configuration does not match the inference model. "
            f"Found {checkpoint.get('model_config')}; expected {MODEL_CONFIG}."
        )

    model = GPTModel(vocab_size=vocab_size, **MODEL_CONFIG)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


if __name__ == "__main__":
    loaded_model, checkpoint_data = load_model()
    print("GPT model loaded successfully.")
    print(f"Training epoch: {checkpoint_data['epoch']}")
    print(f"Training loss: {checkpoint_data['loss']:.4f}")
    print(f"Model parameters: {sum(p.numel() for p in loaded_model.parameters()):,}")
