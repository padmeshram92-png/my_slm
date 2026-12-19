
from inference.load_model import load_model
from inference.generate import generate_text
from tokenizer.bpe_tokenizer import BPETokenizer

print("Loading MyPersonalSLM...")

# Load existing v2 checkpoint
model, checkpoint = load_model()

# Load existing tokenizer
tokenizer = BPETokenizer(
    "tokenizer/tokenizer.json"
)

print("GPT Model Loaded Successfully!")
print("Training Epoch:", checkpoint["epoch"])
print("Training Loss:", checkpoint["loss"])

# Test generation
prompt = "artificial intelligence"

print("\nTesting Text Generation...")
print("Prompt:", prompt)

response = generate_text(
    model=model,
    tokenizer=tokenizer,
    prompt=prompt,
    max_new_tokens=30,
    temperature=0.7,
    top_k=10
)

print("\nGenerated Response:")
print(response)

print("\nMODEL INTEGRATION TEST COMPLETED!")
