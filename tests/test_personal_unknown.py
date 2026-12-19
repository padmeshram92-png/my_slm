
from pathlib import Path
from collections import Counter

from tokenizer.bpe_tokenizer import BPETokenizer

tokenizer = BPETokenizer("tokenizer/tokenizer.json")

text = Path(
    "datasets/personal/personal.txt"
).read_text(encoding="utf-8").lower()

unknown_chars = Counter()

for char in text:
    if char not in tokenizer.initial_chars:
        unknown_chars[char] += 1

print("Unknown characters:")

for char, count in unknown_chars.items():
    print(repr(char), ":", count)

print("Total unknown characters:", sum(unknown_chars.values()))
