
import torch


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt,
    max_new_tokens=50,
    temperature=1.0,
    top_k=10
):
    model.eval()

    device = next(model.parameters()).device

    # Convert prompt into token IDs
    token_ids = tokenizer.encode(prompt)

    if not token_ids:
        raise ValueError("Prompt cannot be empty.")

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    for _ in range(max_new_tokens):

        # Keep only the latest context tokens
        context = input_ids[:, -32:]

        # Predict next token
        logits, _ = model(context)

        next_token_logits = logits[:, -1, :]

        # Temperature controls randomness
        next_token_logits = next_token_logits / max(temperature, 1e-5)

        # Top-k sampling
        if top_k is not None:
            k = min(top_k, next_token_logits.size(-1))
            values, _ = torch.topk(next_token_logits, k)
            threshold = values[:, -1].unsqueeze(-1)

            next_token_logits = next_token_logits.masked_fill(
                next_token_logits < threshold,
                float("-inf")
            )

        # Convert logits into probabilities
        probabilities = torch.softmax(
            next_token_logits,
            dim=-1
        )

        # Select next token
        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        # Add token to sequence
        input_ids = torch.cat(
            [input_ids, next_token],
            dim=1
        )

    # Convert token IDs back to text
    generated_ids = input_ids[0].tolist()

    return tokenizer.decode(generated_ids)
