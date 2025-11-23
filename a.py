import os
import json
import torch
import base64
from datetime import datetime
from PIL import Image
from io import BytesIO

# Import for secure API key loading
from dotenv import load_dotenv

# Import the OpenAI client
from openai import OpenAI

# Imports for local BLIP captioning model
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)


# =====================================================================================
# 🔑 API KEY SETUP
# =====================================================================================
# Loads environment variables (like OPENAI_API_KEY) from a local .env file
load_dotenv() 

# =====================================================================================
# PATH SETUP
# =====================================================================================
INPUT_FOLDER = r"C:\Users\vamsi\OneDrive\Desktop\nndl_end_sem\inputs"
OUTPUT_FOLDER = r"C:\Users\vamsi\OneDrive\Desktop\nndl_end_sem\outputs"
GEN_FOLDER = f"{OUTPUT_FOLDER}/generated_images"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(GEN_FOLDER, exist_ok=True)


# =====================================================================================
# UTILITY: LOAD ALL IMAGES (Needed for main loop)
# =====================================================================================
def load_images(folder):
    valid_ext = [".jpg", ".jpeg", ".png", ".bmp"]
    files = [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in valid_ext]
    return files


# =====================================================================================
# UTILITY: IMAGE FILE HANDLING FOR OPENAI
# =====================================================================================
def create_blank_transparent_png(size: int) -> bytes:
    """Creates a completely transparent PNG mask for the OpenAI Image Edit API."""
    # A fully transparent mask signals the model to edit the entire image based on the prompt.
    mask = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    buffered = BytesIO()
    mask.save(buffered, format="PNG")
    return buffered.getvalue()

def get_image_file_bytes(image_path: str, size: int) -> bytes:
    """Loads a local image, resizes, and converts it to RGBA PNG bytes."""
    # The image must be square (size x size) and in PNG format for the API.
    img = Image.open(image_path).convert("RGBA")
    img = img.resize((size, size))
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return buffered.getvalue()


# =====================================================================================
# MODULE 1: BLIP CAPTIONING
# =====================================================================================
def load_caption_model(device):
    print("\n📥 Loading BLIP model for captioning...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    # Place model on the appropriate device
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(device)
    print("✓ BLIP model ready")
    return processor, model


def generate_caption(processor, model, image, device):
    inputs = processor(image, return_tensors="pt").to(device)
    output = model.generate(**inputs)
    caption = processor.decode(output[0], skip_special_tokens=True)
    return caption


# =====================================================================================
# MODULE 2: SCENARIO GENERATOR (Placeholder)
# =====================================================================================
def load_scenario_generator(device):
    print("\n📥 Skipping complex scenario generator...")
    return None, None 

def generate_scenario(tokenizer_placeholder, model_placeholder, caption, device_placeholder):
    # This acts as the direct prompt for the Image-to-Image step.
    scenario = (
        f"Re-imagine the scene: '{caption}', but in a dramatic cyberpunk, neon-lit style, "
        "with highly detailed digital art elements, volumetric lighting, 8k quality."
    )
    return scenario


# =====================================================================================
# MODULE 3: IMG2IMG PIPELINE (OPENAI API)
# =====================================================================================
def load_img2img_model(device):
    print("\n📥 Initializing OpenAI client for image generation...")
    try:
        # Client automatically reads the OPENAI_API_KEY environment variable loaded by dotenv
        openai_client = OpenAI()
        print("✓ OpenAI client ready")
        return openai_client
    except Exception as e:
        print(f"❌ Failed to initialize OpenAI client: {e}")
        print("Please ensure OPENAI_API_KEY is loaded correctly from .env.")
        return None


def generate_img2img(openai_client, input_image_path, prompt, strength_placeholder=0.70, steps_placeholder=30):

    if not openai_client:
        return None

    image_size = 1024

    try:
        image_bytes = get_image_file_bytes(input_image_path, image_size)
        mask_bytes = create_blank_transparent_png(image_size)

        print("🎨 Calling OpenAI GPT-IMAGE-1-MINI Image Edit API...")

        response = openai_client.images.edit(
            image=("input.png", image_bytes, "image/png"),
            mask=("mask.png", mask_bytes, "image/png"),
            prompt=prompt,
            n=1,
            size=f"{image_size}x{image_size}",
            model="gpt-image-1-mini"
        )

        generated_base64 = response.data[0].b64_json
        output_image = Image.open(BytesIO(base64.b64decode(generated_base64)))

        return output_image

    except Exception as e:
        print(f"❌ OpenAI Image Edit error: {e}")
        return None


# =====================================================================================
# MAIN PIPELINE
# =====================================================================================
def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device}")

    print("\n===============================")
    print(" IMAGE → SCENARIO (Placeholder) → IMG2IMG (OpenAI)")
    print("===============================\n")

    images = load_images(INPUT_FOLDER)
    if not images:
        print(f"❌ No images found in {INPUT_FOLDER}.")
        return

    print("Found images:")
    for img in images:
        print(" -", img)

    try:
        n_scenarios = int(input("\nHow many scenarios per image? (1–5): ").strip())
        n_scenarios = max(1, min(n_scenarios, 5))
    except (EOFError, ValueError):
        print("\nUsing default of 1 scenario.")
        n_scenarios = 1


    # Load models/clients
    caption_proc, caption_model = load_caption_model(device)
    tokenizer_placeholder, model_placeholder = load_scenario_generator(device) 
    
    openai_client = load_img2img_model(device)

    results = []

    print("\n===============================")
    print(" PROCESSING IMAGES")
    print("===============================\n")

    for idx, filename in enumerate(images, start=1):
        print(f"\n[{idx}/{len(images)}] Processing: {filename}")
        image_path = os.path.join(INPUT_FOLDER, filename)
        
        if not os.path.exists(image_path):
             print(f"⚠️ Input file not found: {image_path}. Skipping.")
             continue

        # ----- Step 1: Caption -----
        try:
            image_pil = Image.open(image_path).convert("RGB")
            caption = generate_caption(caption_proc, caption_model, image_pil, device)
            print("📝 Caption:", caption)
        except Exception as e:
            print(f"❌ Error during captioning: {e}. Skipping image.")
            continue


        entry = {
            "image": filename,
            "caption": caption,
            "scenarios": []
        }

        # ----- Step 2 & 3: Scenario (Placeholder) + Img2Img (OpenAI) -----
        for s in range(n_scenarios):
            scenario = generate_scenario(tokenizer_placeholder, model_placeholder, caption, device)
            print(f"\nScenario {s+1} (Fixed Prompt):", scenario)

            print("🎨 Generating image via OpenAI API...")
            
            output = generate_img2img(openai_client, image_path, scenario)

            if output:
                base_name = os.path.splitext(filename)[0]
                out_path = f"{GEN_FOLDER}/{base_name}_scenario{s+1}.png"
                output.save(out_path)
                print("✓ Saved:", out_path)
            else:
                print("❌ Image generation failed")
                out_path = None

            entry["scenarios"].append({
                "scenario": scenario,
                "generated_image": out_path
            })

        results.append(entry)

    # ----- Save JSON -----
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = f"{OUTPUT_FOLDER}/pipeline_results_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\n✓ Saved results to:", json_path)
    print("\nPipeline completed successfully!\n")


# =====================================================================================
if __name__ == "__main__":
    main()