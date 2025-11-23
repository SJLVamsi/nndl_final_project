"""
Configuration file for the Image Captioning and What-If Scenario Generation Pipeline
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "cartoon_blip_dataset"
OUTPUT_DIR = BASE_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
CAPTIONS_DIR = OUTPUT_DIR / "captions"
SCENARIOS_DIR = OUTPUT_DIR / "scenarios"
IMAGES_DIR = OUTPUT_DIR / "generated_images"

# Create directories if they don't exist
for dir_path in [OUTPUT_DIR, CHECKPOINT_DIR, CAPTIONS_DIR, SCENARIOS_DIR, IMAGES_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Model configurations
BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-large"  # Using large for better accuracy
BART_MODEL_NAME = "facebook/bart-large"

# Training hyperparameters
TRAINING_CONFIG = {
    "num_epochs": 5,
    "batch_size": 8,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "warmup_steps": 500,
    "gradient_accumulation_steps": 2,
    "max_grad_norm": 1.0,
    "fp16": True,  # Mixed precision training
    "save_steps": 500,
    "eval_steps": 500,
    "logging_steps": 100,
    "save_total_limit": 3,
}

# Generation parameters
CAPTION_GEN_CONFIG = {
    "max_length": 50,
    "min_length": 10,
    "num_beams": 5,
    "temperature": 1.0,
    "top_k": 50,
    "top_p": 0.95,
    "repetition_penalty": 1.2,
}

SCENARIO_GEN_CONFIG = {
    "max_length": 100,
    "min_length": 20,
    "num_beams": 5,
    "temperature": 1.2,  # Higher temperature for more creative scenarios
    "top_k": 50,
    "top_p": 0.95,
    "repetition_penalty": 1.3,
    "num_return_sequences": 3,  # Generate multiple what-if scenarios
}

# Dataset configuration
DATASET_CONFIG = {
    "train_split_ratio": 0.9,
    "val_split_ratio": 0.1,
    "max_samples": None,  # None means use all samples
    "image_size": 384,  # BLIP-large uses 384x384 images
}

# Device configuration
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Gemini API configuration (optional)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", None)
USE_GEMINI = GEMINI_API_KEY is not None
