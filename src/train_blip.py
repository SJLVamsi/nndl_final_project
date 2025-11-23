"""
BLIP Fine-tuning Script for Image Captioning (FIXED)
Trains BLIP model on the cartoon-blip-captions dataset
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    get_linear_schedule_with_warmup
)
from datasets import load_from_disk
from PIL import Image
from tqdm import tqdm
import json
from pathlib import Path

# Import config from your local file
from config import (
    BLIP_MODEL_NAME,
    DATASET_DIR,
    CHECKPOINT_DIR,
    TRAINING_CONFIG,
    DEVICE,
    DATASET_CONFIG
)


class ImageCaptionDataset(Dataset):
    """Custom dataset for image-caption pairs"""

    def __init__(self, dataset, processor, max_length=50):
        self.dataset = dataset
        self.processor = processor
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item['image']
        caption = item['text']

        # Convert to PIL Image if necessary
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        # Ensure RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Process image and text
        encoding = self.processor(
            images=image,
            text=caption,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        # Remove batch dimension added by the processor
        encoding = {k: v.squeeze(0) for k, v in encoding.items()}

        # --- CRITICAL FIX: Add labels ---
        # The model needs 'labels' to calculate loss. 
        # For captioning, labels are the same as input_ids.
        encoding['labels'] = encoding['input_ids'].clone()
        
        return encoding


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    # Use tqdm for a nice progress bar
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")

    for step, batch in enumerate(progress_bar):
        # Move batch to device
        batch = {k: v.to(device) for k, v in batch.items()}

        # Forward pass
        # outputs.loss will now be calculated because we added 'labels' to the batch
        outputs = model(**batch)
        loss = outputs.loss

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            TRAINING_CONFIG["max_grad_norm"]
        )

        # Update weights
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        # Update metrics
        total_loss += loss.item()
        avg_loss = total_loss / (step + 1)

        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{avg_loss:.4f}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}'
        })

    return total_loss / len(dataloader)


def validate(model, dataloader, device):
    """Validate the model"""
    model.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += outputs.loss.item()

    return total_loss / len(dataloader)


def save_checkpoint(model, processor, epoch, train_loss, val_loss, checkpoint_dir):
    """Save model checkpoint"""
    checkpoint_path = checkpoint_dir / f"checkpoint-epoch-{epoch}"
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    # Save model and processor
    model.save_pretrained(checkpoint_path)
    processor.save_pretrained(checkpoint_path)

    # Save training info
    info = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "model_name": BLIP_MODEL_NAME
    }

    with open(checkpoint_path / "training_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"Checkpoint saved to {checkpoint_path}")


def main():
    """Main training function"""
    print("=" * 80)
    print("BLIP Model Fine-tuning for Image Captioning")
    print("=" * 80)

    # Load dataset
    print(f"\nLoading dataset from {DATASET_DIR}...")
    try:
        dataset = load_from_disk(str(DATASET_DIR))
        print(f"Dataset loaded successfully!")
        print(f"Total samples: {len(dataset['train'])}")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Please ensure the dataset is downloaded correctly.")
        return

    # Split dataset into train and validation
    train_size = int(DATASET_CONFIG["train_split_ratio"] * len(dataset['train']))
    val_size = len(dataset['train']) - train_size

    train_dataset = dataset['train'].select(range(train_size))
    val_dataset = dataset['train'].select(range(train_size, train_size + val_size))

    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Load processor and model
    print(f"\nLoading BLIP model: {BLIP_MODEL_NAME}...")
    processor = BlipProcessor.from_pretrained(BLIP_MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL_NAME)
    model = model.to(DEVICE)

    print(f"Model loaded successfully!")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Create datasets
    train_dataset_obj = ImageCaptionDataset(train_dataset, processor)
    val_dataset_obj = ImageCaptionDataset(val_dataset, processor)

    # Create dataloaders
    train_dataloader = DataLoader(
        train_dataset_obj,
        batch_size=TRAINING_CONFIG["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_dataloader = DataLoader(
        val_dataset_obj,
        batch_size=TRAINING_CONFIG["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Setup optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"]
    )

    total_steps = len(train_dataloader) * TRAINING_CONFIG["num_epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=TRAINING_CONFIG["warmup_steps"],
        num_training_steps=total_steps
    )

    # Training loop
    print("\n" + "=" * 80)
    print("Starting Training")
    print("=" * 80)

    best_val_loss = float('inf')
    training_history = []

    for epoch in range(1, TRAINING_CONFIG["num_epochs"] + 1):
        print(f"\nEpoch {epoch}/{TRAINING_CONFIG['num_epochs']}")
        print("-" * 80)

        # Train
        train_loss = train_epoch(model, train_dataloader, optimizer, scheduler, DEVICE, epoch)

        # Validate
        val_loss = validate(model, val_dataloader, DEVICE)

        print(f"\nEpoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")

        # Save checkpoint
        save_checkpoint(model, processor, epoch, train_loss, val_loss, CHECKPOINT_DIR)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = CHECKPOINT_DIR / "best_model"
            best_model_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_model_path)
            processor.save_pretrained(best_model_path)
            print(f"  ✓ New best model saved! (Val Loss: {val_loss:.4f})")

        # Save training history
        training_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        with open(CHECKPOINT_DIR / "training_history.json", "w") as f:
            json.dump(training_history, f, indent=2)

    print("\n" + "=" * 80)
    print("Training Completed!")
    print("=" * 80)
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best model saved to: {CHECKPOINT_DIR / 'best_model'}")
    print(f"Training history saved to: {CHECKPOINT_DIR / 'training_history.json'}")


if __name__ == "__main__":
    main()