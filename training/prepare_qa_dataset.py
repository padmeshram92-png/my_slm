
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

QA_PATH = PROJECT_ROOT / "datasets" / "general" / "qa.txt"
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed"

random.seed(42)


def prepare_qa_dataset():

    text = QA_PATH.read_text(encoding="utf-8")

    # Separate complete question-answer pairs
    records = [
        block.strip()
        for block in text.split("\n\n")
        if block.strip()
    ]

    # Validate records
    valid_records = []

    for record in records:
        if "question " in record.lower() and "answer " in record.lower():
            valid_records.append(record)

    # Remove duplicates
    valid_records = list(dict.fromkeys(valid_records))

    if len(valid_records) < 2:
        raise ValueError("Not enough valid QA pairs found.")

    random.shuffle(valid_records)

    split_index = int(len(valid_records) * 0.8)

    train_records = valid_records[:split_index]
    validation_records = valid_records[split_index:]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    (OUTPUT_DIR / "qa_train.txt").write_text(
        "\n\n".join(train_records),
        encoding="utf-8"
    )

    (OUTPUT_DIR / "qa_validation.txt").write_text(
        "\n\n".join(validation_records),
        encoding="utf-8"
    )

    print("QA Dataset Preparation Completed!")
    print("Total QA pairs:", len(valid_records))
    print("Training QA pairs:", len(train_records))
    print("Validation QA pairs:", len(validation_records))


if __name__ == "__main__":
    prepare_qa_dataset()
