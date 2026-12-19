
from collections import Counter
from pathlib import Path
import json

DATASET_PATH = Path("datasets/processed/train.txt")
OUTPUT_PATH = Path("tokenizer/tokenizer.json")

NUM_MERGES = 50

# 1. Read dataset
text = DATASET_PATH.read_text(encoding="utf-8")

# 2. Convert text into individual characters
tokens = list(text)

# Preserve original character vocabulary
initial_vocab = list(dict.fromkeys(tokens))

# 3. Train BPE
merges = []

for step in range(NUM_MERGES):

    pair_counts = Counter(zip(tokens, tokens[1:]))

    if not pair_counts:
        break

    best_pair, frequency = pair_counts.most_common(1)[0]

    merged_token = best_pair[0] + best_pair[1]

    new_tokens = []
    i = 0

    while i < len(tokens):

        if (
            i < len(tokens) - 1
            and (tokens[i], tokens[i + 1]) == best_pair
        ):
            new_tokens.append(merged_token)
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1

    tokens = new_tokens
    merges.append(list(best_pair))

    print(
        f"Merge {step + 1}: {best_pair} "
        f"-> {merged_token} | Frequency: {frequency}"
    )

# 4. Build complete vocabulary
vocabulary = ["<PAD>", "<UNK>"]

for token in initial_vocab:
    if token not in vocabulary:
        vocabulary.append(token)

for left, right in merges:
    merged = left + right

    if merged not in vocabulary:
        vocabulary.append(merged)

# 5. Save tokenizer information
tokenizer_data = {
    "vocabulary": vocabulary,
    "merges": merges
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(tokenizer_data, file, indent=4)

print("\nBPE training completed!")
print("Vocabulary size:", len(vocabulary))
print("Total merges:", len(merges))
print("Tokenizer saved:", OUTPUT_PATH)
