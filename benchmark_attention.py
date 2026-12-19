
import time
import copy
import torch
import torch.nn.functional as F

from model.gpt_model import GPTModel

# CPU configuration
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

VOCAB_SIZE = 108
WARMUP_STEPS = 3
BENCHMARK_STEPS = 20

# Create one original model
base_model = GPTModel(
    vocab_size=VOCAB_SIZE,
    embedding_dim=384,
    num_heads=6,
    num_layers=6,
    max_seq_len=256
)

# Both models start with identical weights
manual_model = copy.deepcopy(base_model)
sdpa_model = copy.deepcopy(base_model)

manual_model.train()
sdpa_model.train()

x = torch.randint(0, VOCAB_SIZE, (2, 32))
y = torch.randint(0, VOCAB_SIZE, (2, 32))


def train_step(model, optimizer, return_attention):

    optimizer.zero_grad(set_to_none=True)

    logits, _ = model(
        x,
        return_attention=return_attention
    )

    loss = F.cross_entropy(
        logits.reshape(-1, VOCAB_SIZE),
        y.reshape(-1)
    )

    loss.backward()
    optimizer.step()


def benchmark(model, return_attention):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003
    )

    # Warm-up
    for _ in range(WARMUP_STEPS):
        train_step(model, optimizer, return_attention)

    # Benchmark
    start = time.perf_counter()

    for _ in range(BENCHMARK_STEPS):
        train_step(model, optimizer, return_attention)

    elapsed = time.perf_counter() - start

    return elapsed


print("Benchmarking Manual Attention...")

manual_time = benchmark(
    manual_model,
    return_attention=True
)

print("Benchmarking SDPA Attention...")

sdpa_time = benchmark(
    sdpa_model,
    return_attention=False
)

print("\n========== RESULTS ==========")

print("Manual Attention:", round(manual_time, 4), "seconds")
print("SDPA Attention:", round(sdpa_time, 4), "seconds")

print(
    "Manual Average Step:",
    round(manual_time / BENCHMARK_STEPS, 5),
    "seconds"
)

print(
    "SDPA Average Step:",
    round(sdpa_time / BENCHMARK_STEPS, 5),
    "seconds"
)

if sdpa_time < manual_time:
    improvement = (
        (manual_time - sdpa_time) / manual_time
    ) * 100

    print("SDPA Speed Improvement:", round(improvement, 2), "%")
else:
    difference = (
        (sdpa_time - manual_time) / manual_time
    ) * 100

    print("SDPA is slower by:", round(difference, 2), "%")

print("=============================")
