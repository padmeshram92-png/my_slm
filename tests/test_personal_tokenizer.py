
from pathlib import Path
from tokenizer.bpe_tokenizer import BPETokenizer

TOKENIZER_PATH = "tokenizer/tokenizer.json"
PERSONAL_PATH = "datasets/personal/personal.txt"

tokenizer = BPETokenizer(TOKENIZER_PATH)

text = Path(PERSONAL_PATH).read_text(encoding="utf-8")

# Current tokenizer supports the lowercase characters in our dataset.
normalized_text = text.lower()

token_ids = tokenizer.encode(normalized_text)

unknown_count = token_ids.count(tokenizer.unk_id)

print("Personal Dataset Tokenizer Test")
print("Total characters:", len(text))
print("Total tokens:", len(token_ids))
print("Unknown tokens:", unknown_count)

if unknown_count == 0:
    print("PERSONAL DATASET TEST PASSED!")
else:
    print("UNKNOWN TOKENS FOUND!")
