
from torch.utils.data import DataLoader

from training.dataset import TextDataset


dataset = TextDataset(
    text_path="datasets/processed/train.txt",
    tokenizer_path="tokenizer/tokenizer.json",
    context_length=32
)

# Create DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

print("Total Training Samples:", len(dataset))

# Get one batch
x, y = next(iter(dataloader))

print("Input Shape:", x.shape)
print("Target Shape:", y.shape)

print("\nInput Token IDs:")
print(x[0])

print("\nTarget Token IDs:")
print(y[0])

print("\nDecoded Input:")
from tokenizer.bpe_tokenizer import BPETokenizer

tokenizer = BPETokenizer("tokenizer/tokenizer.json")

print(tokenizer.decode(x[0].tolist()))

print("\nDecoded Target:")
print(tokenizer.decode(y[0].tolist()))
