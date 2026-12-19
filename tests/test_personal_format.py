
from pathlib import Path

PERSONAL_PATH = Path("datasets/personal/personal.txt")

def validate_personal_data():
    text = PERSONAL_PATH.read_text(encoding="utf-8")

    records = [
        block.strip()
        for block in text.split("\n\n")
        if block.strip()
    ]

    valid_records = 0
    errors = []

    for index, record in enumerate(records, start=1):
        lines = record.splitlines()

        if len(lines) != 2:
            errors.append(
                f"Record {index}: Expected 2 lines, found {len(lines)}"
            )
            continue

        question = lines[0].strip()
        answer = lines[1].strip()

        if not question.startswith("question "):
            errors.append(f"Record {index}: Invalid question format")

        if not answer.startswith("answer "):
            errors.append(f"Record {index}: Invalid answer format")

        if question == "question" or answer == "answer":
            errors.append(f"Record {index}: Empty question or answer")
            continue

        if (
            question.startswith("question ")
            and answer.startswith("answer ")
        ):
            valid_records += 1

    print("PERSONAL DATA VALIDATION")
    print("------------------------")
    print("Total records:", len(records))
    print("Valid records:", valid_records)
    print("Errors:", len(errors))

    for error in errors:
        print(error)

    if not errors:
        print("\nPERSONAL DATA VALIDATION PASSED!")
    else:
        print("\nPLEASE FIX THE ERRORS.")

if __name__ == "__main__":
    validate_personal_data()
