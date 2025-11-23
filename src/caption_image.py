"""
Simple script to generate caption for a single image
Usage: python caption_image.py <image_path>
"""

import sys
from pathlib import Path
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

def generate_caption(image_path, use_gpu=False):
    """Generate caption for an image"""
    
    # Load image
    try:
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        print(f"✓ Image loaded: {image_path}")
        print(f"  Size: {image.size}")
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        return None
    
    # Set device
    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
    print(f"\n⚙ Using device: {device.upper()}")
    
    # Load model
    print("\n📥 Loading BLIP model (this may take a moment on first run)...")
    model_name = "Salesforce/blip-image-captioning-large"
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    print("✓ Model loaded successfully!")
    
    # Generate caption
    print("\n🎨 Generating caption...")
    inputs = processor(images=image, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=50,
            min_length=10,
            num_beams=5,
            temperature=1.0,
            top_k=50,
            top_p=0.95,
            repetition_penalty=1.2
        )
    
    caption = processor.decode(outputs[0], skip_special_tokens=True)
    
    return caption


def main():
    """Main function"""
    print("=" * 80)
    print("IMAGE CAPTION GENERATOR")
    print("=" * 80)
    
    # Check arguments
    if len(sys.argv) < 2:
        print("\n❌ Error: No image path provided!")
        print("\nUsage:")
        print("  python caption_image.py <image_path>")
        print("\nExample:")
        print("  python caption_image.py my_image.jpg")
        print("  python caption_image.py C:\\path\\to\\image.png")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Check if file exists
    if not Path(image_path).exists():
        print(f"\n❌ Error: Image not found: {image_path}")
        sys.exit(1)
    
    # Generate caption
    caption = generate_caption(image_path)
    
    if caption:
        print("\n" + "=" * 80)
        print("GENERATED CAPTION:")
        print("=" * 80)
        print(f"\n  📝 {caption}\n")
        print("=" * 80)
    else:
        print("\n❌ Failed to generate caption")
        sys.exit(1)


if __name__ == "__main__":
    main()
