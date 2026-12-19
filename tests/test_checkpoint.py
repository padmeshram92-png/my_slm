
import torch

checkpoint_path = "checkpoints/mypersonal_slm_checkpoint.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

print("Checkpoint Loaded Successfully!")

print("Completed Epoch:", checkpoint["epoch"])
print("Final Loss:", checkpoint["loss"])

print(
    "Model Parameters Saved:",
    len(checkpoint["model_state_dict"])
)

print(
    "Optimizer State Saved:",
    len(checkpoint["optimizer_state_dict"])
)
