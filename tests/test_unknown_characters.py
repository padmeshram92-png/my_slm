
from pathlib import Path
from collections import Counter

from tokenizer.bpe_tokenizer import BPETokenizer

tokenizer = BPETokenizer("tokenizer/tokenizer.json")

files = [
    Path("datasets/processed/train.txt"),
    Path("datasets/processed/validation.txt")
]

unknown_chars = Counter()

for file_path in files:

    text = file_path.read_text(encoding="utf-8")

    for char in text:
        if char not in tokenizer.initial_chars:
            unknown_chars[char] += 1

    print("Checked:", file_path.name)

print("\nUnknown characters:")

for char, count in unknown_chars.items():
    print(repr(char), ":", count)

print("\nTotal unknown characters:", sum(unknown_chars.values()))
