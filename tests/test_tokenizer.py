
from tokenizer.bpe_tokenizer import BPETokenizer

# Load tokenizer
tokenizer = BPETokenizer(
    "tokenizer/tokenizer.json"
)

# Test sentence
text = "Artificial intelligence"

# Encode
token_ids = tokenizer.encode(text)

# Decode
decoded_text = tokenizer.decode(token_ids)

print("Original Text:", text)
print("Token IDs:", token_ids)
print("Decoded Text:", decoded_text)

# Verify
print("Round Trip:", text == decoded_text)
