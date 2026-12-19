
import re
import random
from pathlib import Path


# Dataset folders
GENERAL_DIR = Path("datasets/general")
PROCESSED_DIR = Path("datasets/processed")

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def read_general_file(file_path):
    text = file_path.read_text(encoding="utf-8")

    sentences = re.split(r"(?<=[.!?])\s+", text)

    return [
        clean_text(sentence)
        for sentence in sentences
        if clean_text(sentence)
    ]


def read_qa_file(file_path):
    text = file_path.read_text(encoding="utf-8")

    # Each blank-line-separated block is one QA pair
    qa_pairs = re.split(r"\n\s*\n", text)

    return [
        clean_text(pair)
        for pair in qa_pairs
        if clean_text(pair)
    ]

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

def prepare_dataset():

    all_records = []

    text_files = sorted(GENERAL_DIR.glob("*.txt"))

    for file_path in text_files:

        print("Reading:", file_path.name)

        if file_path.name.lower() == "qa.txt":
            records = read_qa_file(file_path)
        else:
            records = read_general_file(file_path)

        all_records.extend(records)

    # Remove duplicate records
    unique_records = list(dict.fromkeys(all_records))

    # Shuffle records
    random.shuffle(unique_records)

    # Train / Validation split
    split_index = int(len(unique_records) * 0.8)

    train_records = unique_records[:split_index]
    validation_records = unique_records[split_index:]

    # Save training data
    (PROCESSED_DIR / "train.txt").write_text(
        "\n".join(train_records),
        encoding="utf-8"
    )

    # Save validation data
    (PROCESSED_DIR / "validation.txt").write_text(
        "\n".join(validation_records),
        encoding="utf-8"
    )

    print("\nDataset Preparation Completed!")

    print("Total Records:", len(unique_records))
    print("Training Records:", len(train_records))
    print("Validation Records:", len(validation_records))


if __name__ == "__main__":
    prepare_dataset()
