#!/usr/bin/env python3
import os
import sys

print("=" * 50)
print("Starting dataset download script")
print("=" * 50)
sys.stdout.flush()

try:
    print("\n1. Importing datasets library...")
    sys.stdout.flush()
    from datasets import load_dataset
    print("   ✓ Import successful")
    sys.stdout.flush()
    
    print("\n2. Downloading dataset from Hugging Face...")
    print("   URL: https://huggingface.co/datasets/Norod78/cartoon-blip-captions")
    sys.stdout.flush()
    
    dataset = load_dataset("Norod78/cartoon-blip-captions")
    print("   ✓ Dataset loaded successfully!")
    sys.stdout.flush()
    
    print("\n3. Dataset structure:")
    print(dataset)
    sys.stdout.flush()
    
    print("\n4. Saving dataset to disk...")
    sys.stdout.flush()
    save_path = "cartoon_blip_dataset"
    dataset.save_to_disk(save_path)
    print(f"   ✓ Dataset saved to: {os.path.abspath(save_path)}")
    sys.stdout.flush()
    
    print("\n" + "=" * 50)
    print("DOWNLOAD COMPLETE!")
    print("=" * 50)
    sys.stdout.flush()
    
except Exception as e:
    print(f"\n❌ ERROR: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc()
    sys.exit(1)
