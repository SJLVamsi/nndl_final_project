"""
Interactive Image Caption Generator
Upload any image and get an AI-generated caption
"""

import os
import tkinter as tk
from tkinter import filedialog
from pathlib import Path
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration


def select_image():
    """Open file dialog to select an image"""
    print("\n📂 Opening file dialog...")
    print("   Please select an image file...")
    
    # Create a hidden root window
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    
    # Open file dialog
    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp *.gif *.webp"),
            ("JPEG Files", "*.jpg *.jpeg"),
            ("PNG Files", "*.png"),
            ("All Files", "*.*")
        ]
    )
    
    root.destroy()
    
    if not file_path:
        print("\n❌ No image selected!")
        return None
    
    return file_path


def generate_caption(image_path):
    """Generate caption for the selected image"""
    
    # Load image
    try:
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        print(f"\n✓ Image loaded successfully!")
        print(f"  Path: {image_path}")
        print(f"  Size: {image.size}")
        print(f"  Format: {image.format}")
    except Exception as e:
        print(f"\n❌ Error loading image: {e}")
        return None
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n⚙  Device: {device.upper()}")
    
    # Load model
    print("\n📥 Loading BLIP model...")
    print("   (This may take a moment on first run - downloading ~1-2GB)")
    
    model_name = "Salesforce/blip-image-captioning-large"
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    
    print("✓ Model loaded!")
    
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
            repetition_penalty=1.2
        )
    
    caption = processor.decode(outputs[0], skip_special_tokens=True)
    
    return caption


def main():
    """Main interactive function"""
    print("=" * 80)
    print("INTERACTIVE IMAGE CAPTION GENERATOR")
    print("=" * 80)
    print("\nThis tool uses AI to generate captions for any image you select.")
    print("Supported formats: JPG, PNG, BMP, GIF, WEBP")
    print("\n" + "=" * 80)
    
    while True:
        print("\n\nOptions:")
        print("  1. Upload and caption an image")
        print("  2. Exit")
        
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == "2":
            print("\n👋 Thank you for using Image Caption Generator!")
            print("=" * 80)
            break
        
        elif choice == "1":
            # Select image
            image_path = select_image()
            
            if image_path:
                # Generate caption
                caption = generate_caption(image_path)
                
                if caption:
                    print("\n" + "=" * 80)
                    print("✨ GENERATED CAPTION:")
                    print("=" * 80)
                    print(f"\n  📝 {caption}\n")
                    print("=" * 80)
                    
                    # Ask if user wants to save
                    save = input("\nWould you like to save this caption? (y/n): ").strip().lower()
                    if save == 'y':
                        output_file = Path("caption_output.txt")
                        with open(output_file, 'a', encoding='utf-8') as f:
                            f.write(f"\nImage: {image_path}\n")
                            f.write(f"Caption: {caption}\n")
                            f.write("-" * 80 + "\n")
                        print(f"\n✓ Caption saved to: {output_file.absolute()}")
                else:
                    print("\n❌ Failed to generate caption")
        else:
            print("\n❌ Invalid choice! Please enter 1 or 2.")
    

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
