
import torch
import torch.nn as nn


class LanguageModelLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.loss_function = nn.CrossEntropyLoss()

    def forward(self, logits, targets):

        # logits shape: (batch, sequence, vocabulary)
        # targets shape: (batch, sequence)

        batch_size, sequence_length, vocab_size = logits.shape

        # Reshape logits
        logits = logits.reshape(
            batch_size * sequence_length,
            vocab_size
        )

        # Reshape targets
        targets = targets.reshape(
            batch_size * sequence_length
        )

        # Calculate loss
        loss = self.loss_function(logits, targets)

        return loss
