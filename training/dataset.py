
import torch
from torch.utils.data import Dataset

from tokenizer.bpe_tokenizer import BPETokenizer


class TextDataset(Dataset):

    def __init__(
        self,
        text_path,
        tokenizer_path,
        context_length=32
    ):
        super().__init__()

        # Load tokenizer
        self.tokenizer = BPETokenizer(tokenizer_path)

        # Load text dataset
        with open(text_path, "r", encoding="utf-8") as file:
            text = file.read()

        # Convert text into token IDs
        self.token_ids = self.tokenizer.encode(text)

        # Context length
        self.context_length = context_length

        # Check dataset size
        if len(self.token_ids) <= context_length:
            raise ValueError(
                f"Not enough tokens! Got {len(self.token_ids)} tokens. "
                f"Need at least {context_length + 1} tokens. "
                "Try a smaller context_length or add more training text."
            )

    def __len__(self):

        return len(self.token_ids) - self.context_length

    def __getitem__(self, index):

        # Input sequence
        x = self.token_ids[
            index : index + self.context_length
        ]

        # Target sequence (shifted by one token)
        y = self.token_ids[
            index + 1 : index + self.context_length + 1
        ]

        # Convert to PyTorch tensors
        x = torch.tensor(x, dtype=torch.long)
        y = torch.tensor(y, dtype=torch.long)

        return x, y
