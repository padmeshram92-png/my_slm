
from tokenizer.bpe_tokenizer import BPETokenizer

tokenizer = BPETokenizer("tokenizer/tokenizer.json")

test_text = (
    "question What is artificial intelligence? "
    "answer Artificial intelligence is a field of computer science."
)

token_ids = tokenizer.encode(test_text)
decoded_text = tokenizer.decode(token_ids)

print("Original:", test_text)
print("Token IDs:", token_ids)
print("Decoded:", decoded_text)

print("\nUnknown tokens:", token_ids.count(tokenizer.unk_id))

if "\ufffd" in decoded_text:
    print("WARNING: Unknown characters detected.")
else:
    print("Tokenizer test completed.")
