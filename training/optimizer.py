
import torch


def create_optimizer(
    model,
    learning_rate=0.0003,
    weight_decay=0.01
):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    return optimizer
