"""
Image Caption Generator using BLIP
Generates captions for images using fine-tuned or pretrained BLIP model
"""

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from pathlib import Path
import json
from typing import Union, List, Dict

from config import (
    BLIP_MODEL_NAME,
    CHECKPOINT_DIR,
    CAPTION_GEN_CONFIG,
    DEVICE
)


class CaptionGenerator:
    """BLIP-based image caption generator"""

    def __init__(self, model_path: Union[str, Path] = None, use_finetuned: bool = True):
        """
        Initialize the caption generator

        Args:
            model_path: Path to the model checkpoint. If None, uses best_model or pretrained.
            use_finetuned: Whether to use fine-tuned model (if available)
        """
        print("Initializing Caption Generator...")

        # Determine which model to use
        if model_path is None:
            best_model_path = CHECKPOINT_DIR / "best_model"
            if use_finetuned and best_model_path.exists():
                model_path = best_model_path
                print(f"Loading fine-tuned model from: {model_path}")
            else:
                model_path = BLIP_MODEL_NAME
                print(f"Loading pretrained model: {model_path}")
        else:
            print(f"Loading model from: {model_path}")

        # Load processor and model
        self.processor = BlipProcessor.from_pretrained(model_path)
        self.model = BlipForConditionalGeneration.from_pretrained(model_path)
        self.model = self.model.to(DEVICE)
        self.model.eval()

        print(f"Model loaded successfully on {DEVICE}!")

    def generate_caption(
        self,
        image: Union[str, Path, Image.Image],
        **generation_kwargs
    ) -> str:
        """
        Generate caption for a single image

        Args:
            image: Image path or PIL Image object
            **generation_kwargs: Additional generation parameters

        Returns:
            Generated caption string
        """
        # Load image if path is provided
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        # Ensure RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Prepare generation config
        gen_config = CAPTION_GEN_CONFIG.copy()
        gen_config.update(generation_kwargs)

        # Process image
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        # Generate caption
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_length=gen_config["max_length"],
                min_length=gen_config["min_length"],
                num_beams=gen_config["num_beams"],
                temperature=gen_config["temperature"],
                top_k=gen_config["top_k"],
                top_p=gen_config["top_p"],
                repetition_penalty=gen_config["repetition_penalty"]
            )

        # Decode caption
        caption = self.processor.decode(output_ids[0], skip_special_tokens=True)

        return caption

    def generate_captions_batch(
        self,
        images: List[Union[str, Path, Image.Image]],
        batch_size: int = 8,
        **generation_kwargs
    ) -> List[str]:
        """
        Generate captions for multiple images in batches

        Args:
            images: List of image paths or PIL Image objects
            batch_size: Batch size for processing
            **generation_kwargs: Additional generation parameters

        Returns:
            List of generated captions
        """
        captions = []

        # Process in batches
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]

            # Load and convert images
            pil_images = []
            for img in batch:
                if isinstance(img, (str, Path)):
                    img = Image.open(img)
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                pil_images.append(img)

            # Prepare generation config
            gen_config = CAPTION_GEN_CONFIG.copy()
            gen_config.update(generation_kwargs)

            # Process batch
            inputs = self.processor(images=pil_images, return_tensors="pt", padding=True)
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

            # Generate captions
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_length=gen_config["max_length"],
                    min_length=gen_config["min_length"],
                    num_beams=gen_config["num_beams"],
                    temperature=gen_config["temperature"],
                    top_k=gen_config["top_k"],
                    top_p=gen_config["top_p"],
                    repetition_penalty=gen_config["repetition_penalty"]
                )

            # Decode captions
            batch_captions = [
                self.processor.decode(ids, skip_special_tokens=True)
                for ids in output_ids
            ]
            captions.extend(batch_captions)

        return captions

    def generate_with_confidence(
        self,
        image: Union[str, Path, Image.Image],
        num_samples: int = 5,
        **generation_kwargs
    ) -> Dict[str, any]:
        """
        Generate caption with confidence score based on multiple samples

        Args:
            image: Image path or PIL Image object
            num_samples: Number of captions to generate for confidence estimation
            **generation_kwargs: Additional generation parameters

        Returns:
            Dictionary with 'caption', 'confidence', and 'alternatives'
        """
        # Load image if path is provided
        if isinstance(image, (str, Path)):
            image = Image.open(image)

        # Ensure RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Generate multiple captions
        captions = []
        for _ in range(num_samples):
            caption = self.generate_caption(image, **generation_kwargs)
            captions.append(caption)

        # Find most common caption
        from collections import Counter
        caption_counts = Counter(captions)
        most_common = caption_counts.most_common(1)[0]
        best_caption = most_common[0]
        confidence = most_common[1] / num_samples

        return {
            'caption': best_caption,
            'confidence': confidence,
            'alternatives': list(set(captions))
        }


def demo():
    """Demo function to test caption generation"""
    print("=" * 80)
    print("BLIP Caption Generator Demo")
    print("=" * 80)

    # Initialize generator
    generator = CaptionGenerator(use_finetuned=True)

    # Load sample from dataset
    from datasets import load_from_disk
    from config import DATASET_DIR

    dataset = load_from_disk(str(DATASET_DIR))
    sample = dataset['train'][0]

    print("\nGenerating caption for sample image...")
    image = sample['image']
    ground_truth = sample['text']

    # Generate caption
    caption = generator.generate_caption(image)

    print(f"\nGround Truth: {ground_truth}")
    print(f"Generated: {caption}")

    # Generate with confidence
    print("\nGenerating with confidence estimation...")
    result = generator.generate_with_confidence(image, num_samples=3)

    print(f"\nBest Caption: {result['caption']}")
    print(f"Confidence: {result['confidence']:.2f}")
    print(f"Alternatives: {result['alternatives']}")


if __name__ == "__main__":
    demo()
