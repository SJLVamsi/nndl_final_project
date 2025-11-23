"""
Batch Image Caption Generator
Automatically generates captions for all images in the 'inputs' folder
"""

import os
from pathlib import Path
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from datetime import datetime
import json


def get_images_from_folder(folder_path):
    """Get all image files from the inputs folder"""
    supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
    image_files = []
    
    folder = Path(folder_path)
    if not folder.exists():
        print(f"❌ Folder not found: {folder_path}")
        print(f"   Creating folder: {folder_path}")
        folder.mkdir(parents=True, exist_ok=True)
        return []
    
    for file in folder.iterdir():
        if file.is_file() and file.suffix.lower() in supported_formats:
            image_files.append(file)
    
    return sorted(image_files)


def generate_caption(image_path, processor, model, device):
    """Generate caption for a single image"""
    try:
        # Load image
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Generate caption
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
        return caption, None
        
    except Exception as e:
        return None, str(e)


def main():
    """Main function to process all images in inputs folder"""
    print("=" * 80)
    print("BATCH IMAGE CAPTION GENERATOR")
    print("=" * 80)
    print("\nThis tool generates captions for all images in the 'inputs' folder.")
    print("=" * 80)
    
    # Setup paths
    script_dir = Path(__file__).parent
    inputs_folder = script_dir.parent / "inputs"
    outputs_folder = script_dir.parent / "outputs"
    outputs_folder.mkdir(parents=True, exist_ok=True)
    
    print(f"\n📁 Input folder: {inputs_folder}")
    print(f"📁 Output folder: {outputs_folder}")
    
    # Get all images
    image_files = get_images_from_folder(inputs_folder)
    
    if not image_files:
        print(f"\n⚠️  No images found in '{inputs_folder}'")
        print(f"\nPlease add images to the 'inputs' folder and run again.")
        print(f"Supported formats: JPG, PNG, BMP, GIF, WEBP")
        return
    
    print(f"\n✓ Found {len(image_files)} image(s) to process")
    
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n⚙  Using device: {device.upper()}")
    
    # Load model
    print("\n📥 Loading BLIP model...")
    print("   (This may take a moment on first run)")
    
    model_name = "Salesforce/blip-image-captioning-large"
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    
    print("✓ Model loaded successfully!")
    
    # Process all images
    print("\n" + "=" * 80)
    print("PROCESSING IMAGES")
    print("=" * 80)
    
    results = []
    successful = 0
    failed = 0
    
    for idx, image_path in enumerate(image_files, 1):
        print(f"\n[{idx}/{len(image_files)}] Processing: {image_path.name}")
        
        caption, error = generate_caption(image_path, processor, model, device)
        
        if caption:
            print(f"  ✓ Caption: {caption}")
            results.append({
                "filename": image_path.name,
                "path": str(image_path),
                "caption": caption,
                "status": "success"
            })
            successful += 1
        else:
            print(f"  ❌ Error: {error}")
            results.append({
                "filename": image_path.name,
                "path": str(image_path),
                "caption": None,
                "error": error,
                "status": "failed"
            })
            failed += 1
    
    # Save results
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save as JSON
    json_file = outputs_folder / f"captions_{timestamp}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n✓ JSON saved: {json_file}")
    
    # Save as TXT (readable format)
    txt_file = outputs_folder / f"captions_{timestamp}.txt"
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write("IMAGE CAPTIONS\n")
        f.write("=" * 80 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Images: {len(image_files)}\n")
        f.write(f"Successful: {successful}\n")
        f.write(f"Failed: {failed}\n")
        f.write("=" * 80 + "\n\n")
        
        for result in results:
            f.write(f"Image: {result['filename']}\n")
            if result['status'] == 'success':
                f.write(f"Caption: {result['caption']}\n")
            else:
                f.write(f"Error: {result.get('error', 'Unknown error')}\n")
            f.write("-" * 80 + "\n\n")
    
    print(f"✓ Text file saved: {txt_file}")
    
    # Save as CSV
    csv_file = outputs_folder / f"captions_{timestamp}.csv"
    with open(csv_file, 'w', encoding='utf-8') as f:
        f.write("Filename,Caption,Status\n")
        for result in results:
            filename = result['filename']
            caption = result.get('caption', '').replace('"', '""')  # Escape quotes
            status = result['status']
            f.write(f'"{filename}","{caption}","{status}"\n')
    
    print(f"✓ CSV saved: {csv_file}")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"\n  Total Images Processed: {len(image_files)}")
    print(f"  Successful: {successful}")
    print(f"  Failed: {failed}")
    print(f"\n  Results saved to: {outputs_folder}")
    print("\n" + "=" * 80)
    
    # Display all captions
    if successful > 0:
        print("\nALL GENERATED CAPTIONS:")
        print("=" * 80)
        for result in results:
            if result['status'] == 'success':
                print(f"\n📸 {result['filename']}")
                print(f"📝 {result['caption']}")
                print("-" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
