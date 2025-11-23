import sys
from datasets import load_dataset

# Download the cartoon-blip-captions dataset
print("Downloading dataset from Hugging Face...", flush=True)
sys.stdout.flush()

try:
    dataset = load_dataset("Norod78/cartoon-blip-captions")
    print("Dataset loaded successfully!", flush=True)
    
    # Save the dataset locally
    print("Saving dataset locally...", flush=True)
    dataset.save_to_disk("cartoon_blip_dataset")
    
    print("Dataset downloaded and saved successfully!", flush=True)
    print(f"\nDataset info:", flush=True)
    print(dataset, flush=True)
except Exception as e:
    print(f"Error: {e}", flush=True)
    sys.exit(1)
