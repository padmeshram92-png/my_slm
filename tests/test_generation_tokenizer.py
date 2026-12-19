from tokenizer.bpe_tokenizer import BPETokenizer

tokenizer = BPETokenizer("tokenizer/tokenizer.json")

test_texts = [
    "Artificial intelligence",
    "Hello world",
    "Python programming",
    "Machine learning is useful",
    "Good morning!"
]

for text in test_texts:
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print("\nOriginal:", text)
    print("Decoded:", decoded)
    print("Round Trip:", text == decoded)
    