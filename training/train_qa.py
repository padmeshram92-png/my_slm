
"""Train MyPersonalSLM on the separate QA dataset."""

import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.gpt_model import GPTModel
from training.dataset import TextDataset
from training.loss import LanguageModelLoss
from training.optimizer import create_optimizer


TOKENIZER_PATH = PROJECT_ROOT / "tokenizer" / "tokenizer.json"

TRAIN_PATH = PROJECT_ROOT / "datasets" / "processed" / "qa_train.txt"

VALIDATION_PATH = (
    PROJECT_ROOT / "datasets" / "processed" / "qa_validation.txt"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" / "mypersonal_slm_qa_checkpoint.pth"
)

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


def save_checkpoint(epoch, model, optimizer, train_loss, validation_loss, vocab_size):

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "vocab_size": vocab_size,
        "model_config": MODEL_CONFIG.copy(),
    }

    temporary_path = CHECKPOINT_PATH.with_name(
        CHECKPOINT_PATH.name + ".tmp"
    )

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, CHECKPOINT_PATH)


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

    with TOKENIZER_PATH.open("r", encoding="utf-8") as file:
        tokenizer_data = json.load(file)

    vocab_size = len(tokenizer_data["vocabulary"])

    if CHECKPOINT_PATH.exists():
        raise FileExistsError(
            f"QA checkpoint already exists: {CHECKPOINT_PATH}\n"
            "Rename or back it up before starting a new experiment."
        )

    cpu_threads = min(4, os.cpu_count() or 1)

    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(1)

    device = torch.device("cpu")

    train_dataset = TextDataset(
        str(TRAIN_PATH),
        str(TOKENIZER_PATH),
        CONTEXT_LENGTH,
    )

    validation_dataset = TextDataset(
        str(VALIDATION_PATH),
        str(TOKENIZER_PATH),
        CONTEXT_LENGTH,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = GPTModel(
        vocab_size=vocab_size,
        **MODEL_CONFIG,
    ).to(device)

    loss_function = LanguageModelLoss()

    optimizer = create_optimizer(
        model,
        learning_rate=LEARNING_RATE,
    )

    print("MyPersonalSLM QA Training")
    print("Device:", device)
    print("Vocabulary size:", vocab_size)
    print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        total_tokens = 0

        start = time.perf_counter()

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

        train_loss = total_loss / total_tokens

        validation_loss = calculate_loss(
            model,
            validation_loader,
            loss_function,
            device,
        )

        duration = time.perf_counter() - start

        save_checkpoint(
            epoch + 1,
            model,
            optimizer,
            train_loss,
            validation_loss,
            vocab_size,
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"train_loss={train_loss:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"duration={duration:.1f}s"
        )

    print("\nQA Training Completed!")
    print("Checkpoint:", CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
