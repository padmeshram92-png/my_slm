
from pathlib import Path
from tokenizer.bpe_tokenizer import BPETokenizer

tokenizer = BPETokenizer("tokenizer/tokenizer.json")

files = [
    Path("datasets/processed/train.txt"),
    Path("datasets/processed/validation.txt")
]

total_unknown = 0

for file_path in files:

    text = file_path.read_text(encoding="utf-8")

    token_ids = tokenizer.encode(text)

    unknown_count = token_ids.count(tokenizer.unk_id)

    total_unknown += unknown_count

    print("\nFile:", file_path.name)
    print("Total tokens:", len(token_ids))
    print("Unknown tokens:", unknown_count)

print("\nTotal unknown tokens:", total_unknown)

if total_unknown == 0:
    print("FULL DATASET TOKENIZER TEST PASSED!")
else:
    print("UNKNOWN TOKENS FOUND!")
