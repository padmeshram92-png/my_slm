"""Pretrain MyPersonalSLM and save a resumable checkpoint after each epoch."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# When launched as `python training/pretrain.py`, Python starts with the
# training directory on sys.path. Add the project root for local package imports.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.gpt_model import GPTModel
from training.dataset import TextDataset
from training.loss import LanguageModelLoss
from training.optimizer import create_optimizer


TOKENIZER_PATH = PROJECT_ROOT / "tokenizer" / "tokenizer.json"
TRAIN_PATH = PROJECT_ROOT / "datasets" / "processed" / "train.txt"
VALIDATION_PATH = PROJECT_ROOT / "datasets" / "processed" / "validation.txt"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "mypersonal_slm_v2_checkpoint.pth"

# Keep the requested GPT architecture unchanged.
MODEL_CONFIG = {
    "embedding_dim": 384,
    "num_heads": 6,
    "num_layers": 6,
    "max_seq_len": 256,
}
CONTEXT_LENGTH = 32
BATCH_SIZE = 2
EPOCHS = 5
LEARNING_RATE = 0.0003


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the v2 checkpoint after checking its vocabulary and architecture.",
    )
    return parser.parse_args()


def load_checkpoint(path, model, optimizer, vocab_size):
    """Load only a v2 checkpoint whose tokenizer and model config match."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    required = {
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "loss",
        "vocab_size",
        "model_config",
    }
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(
            f"Checkpoint {path} is missing required metadata: {sorted(missing)}. "
            "It cannot be resumed safely."
        )
    if checkpoint["vocab_size"] != vocab_size:
        raise ValueError(
            f"Checkpoint vocabulary size is {checkpoint['vocab_size']}, "
            f"but the current tokenizer has {vocab_size}. Refusing to load it."
        )
    if checkpoint["model_config"] != MODEL_CONFIG:
        raise ValueError(
            "Checkpoint model configuration does not match this training script. "
            f"Checkpoint: {checkpoint['model_config']}; expected: {MODEL_CONFIG}."
        )

    # strict=True also checks every tensor name and shape before continuing.
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return int(checkpoint["epoch"])


def save_checkpoint(path, epoch, model, optimizer, loss, vocab_size):
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
        "vocab_size": vocab_size,
        "model_config": MODEL_CONFIG.copy(),
    }

    # Write to a temporary sibling, then replace the previous v2 checkpoint.
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def calculate_loss(model, dataloader, loss_function, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            logits, _ = model(x)
            loss = loss_function(logits, y)
            token_count = y.numel()
            total_loss += loss.item() * token_count
            total_tokens += token_count

    if total_tokens == 0:
        raise ValueError("Validation dataset produced no batches.")
    return total_loss / total_tokens


def main():
    args = parse_args()
    with TOKENIZER_PATH.open("r", encoding="utf-8") as file:
        tokenizer_data = json.load(file)
    vocab_size = len(tokenizer_data["vocabulary"])

    # Small, in-memory data and CPU-only training: keep DataLoader workers off.
    cpu_threads = min(4, os.cpu_count() or 1)
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")

    train_dataset = TextDataset(
        text_path=str(TRAIN_PATH),
        tokenizer_path=str(TOKENIZER_PATH),
        context_length=CONTEXT_LENGTH,
    )
    validation_dataset = TextDataset(
        text_path=str(VALIDATION_PATH),
        tokenizer_path=str(TOKENIZER_PATH),
        context_length=CONTEXT_LENGTH,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    model = GPTModel(vocab_size=vocab_size, **MODEL_CONFIG).to(device)
    loss_function = LanguageModelLoss()
    optimizer = create_optimizer(model, learning_rate=LEARNING_RATE)

    start_epoch = 0
    if args.resume:
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(
                f"Cannot resume: v2 checkpoint not found at {CHECKPOINT_PATH}"
            )
        start_epoch = load_checkpoint(
            CHECKPOINT_PATH, model, optimizer, vocab_size
        )
        if start_epoch >= EPOCHS:
            print(
                f"Checkpoint already completed {start_epoch} epochs; "
                f"configured total is {EPOCHS}. Nothing to train."
            )
            return

    print(f"Device: {device} ({cpu_threads} CPU threads)")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Batch size: {BATCH_SIZE}; context length: {CONTEXT_LENGTH}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(validation_dataset)}")
    if start_epoch:
        print(f"Resuming at epoch {start_epoch + 1}/{EPOCHS}")

    total_start = time.perf_counter()
    for epoch_index in range(start_epoch, EPOCHS):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = loss_function(logits, y)
            loss.backward()
            optimizer.step()

            token_count = y.numel()
            total_loss += loss.item() * token_count
            total_tokens += token_count

        if total_tokens == 0:
            raise ValueError("Training dataset produced no batches.")
        training_loss = total_loss / total_tokens
        validation_loss = calculate_loss(
            model, validation_loader, loss_function, device
        )
        epoch_duration = time.perf_counter() - epoch_start
        completed_epoch = epoch_index + 1

        # Store the training loss as the checkpoint's primary loss field.
        save_checkpoint(
            CHECKPOINT_PATH,
            completed_epoch,
            model,
            optimizer,
            training_loss,
            vocab_size,
        )
        print(
            f"Epoch [{completed_epoch}/{EPOCHS}] "
            f"train_loss={training_loss:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"duration={epoch_duration:.1f}s "
            f"checkpoint={CHECKPOINT_PATH.name}"
        )

    print(f"Total training time: {time.perf_counter() - total_start:.1f}s")
    print(f"Checkpoint saved to: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
