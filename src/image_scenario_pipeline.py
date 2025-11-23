"""
Complete Project Pipeline: Custom BLIP -> Scenario Generation -> SDXL Image Generation
"""

from pathlib import Path
from datetime import datetime
import argparse
import json
import random
import sys
import traceback
import os

from PIL import Image
import torch

# Local module for custom logic
try:
    from scenario_generator import ScenarioGenerator
except Exception:
    ScenarioGenerator = None

SUPPORTED_IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp']

def get_images_from_folder(folder_path: Path):
    folder_path = Path(folder_path)
    files = []
    for ext in SUPPORTED_IMAGE_EXTS:
        files.extend(folder_path.glob(f"*{ext}"))
        files.extend(folder_path.glob(f"*{ext.upper()}"))
    return sorted(files)

def detect_device(prefer_cuda: bool = True) -> str:
    if prefer_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"

def load_blip_model(device: str, model_path: str = None):
    """
    Loads BLIP. If model_path is provided and exists, loads that (your trained model).
    Otherwise defaults to Salesforce/blip-image-captioning-large.
    """
    try:
        from transformers import BlipProcessor, BlipForConditionalGeneration
    except Exception as e:
        raise RuntimeError("Pip install transformers torch")

    # Determine which model to load
    if model_path and os.path.exists(model_path):
        print(f"Loading CUSTOM fine-tuned BLIP from: {model_path}")
        load_source = model_path
    else:
        print("Loading DEFAULT BLIP (Salesforce/blip-image-captioning-large)...")
        load_source = "Salesforce/blip-image-captioning-large"

    try:
        processor = BlipProcessor.from_pretrained(load_source)
        model = BlipForConditionalGeneration.from_pretrained(load_source)
        model = model.to(device)
        model.eval()
        return processor, model
    except Exception as e:
        raise RuntimeError(f"Failed to load BLIP model from {load_source}: {e}")

def caption_image(image_path: Path, processor, model, device: str):
    from PIL import Image as PILImage
    try:
        img = PILImage.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')

        inputs = processor(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=50,
                min_length=6,
                num_beams=4,
            )
        caption = processor.decode(outputs[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        raise RuntimeError(f"Captioning failed for {image_path}: {e}")

def default_transforms():
    return [
        # Universal action scenarios - work for any character/object
        "suddenly starts moving/running very fast, motion blur, dynamic action",
        "is jumping high in the air, mid-leap, floating, airborne",
        "is falling down rapidly, tumbling, losing balance, dropping",
        "starts spinning/rotating rapidly, dizzy, whirling motion",
        "explodes into many pieces, shattering, breaking apart dramatically",
        "multiplies into many identical copies, duplicates filling the scene",
        "grows much larger/bigger, giant-sized, towering over everything",
        "shrinks down tiny/small, miniature, dwarfed by surroundings",
        "starts glowing brightly, emitting light, luminous, radiant",
        "becomes transparent/invisible, see-through, fading away, ghostly",
        
        # Environmental change scenarios - universal situations
        "suddenly surrounded by fire and flames, everything burning, inferno",
        "underwater with bubbles rising, submerged, aquatic environment, swimming",
        "in outer space with stars and planets, zero gravity, cosmic, floating",
        "caught in heavy rain and storm, soaking wet, lightning, thunder",
        "covered in snow and ice, frozen environment, winter, blizzard",
        "in complete darkness with only one light source, shadowy, mysterious",
        "floating in the clouds and sky, high altitude, aerial, heavenly",
        "sinking into quicksand or mud, stuck, struggling, being pulled down",
        "inside a tornado/whirlwind, spinning chaos, wind vortex, swirling",
        "during an earthquake with ground cracking, shaking, unstable",
        
        # Emotional/reaction scenarios - universal expressions
        "looking very scared and frightened, terrified expression, fear, panic",
        "extremely happy and excited, joyful, celebrating, cheerful, smiling",
        "very angry and furious, mad, aggressive, hostile, rage",
        "crying with tears streaming down, sad, heartbroken, weeping, depressed",
        "surprised and shocked, mouth open wide, amazed, astonished, startled",
        "laughing hysterically, giggling uncontrollably, humorous, comedy",
        "sleeping peacefully, eyes closed, dreaming, resting, calm, relaxed",
        "looking confused and puzzled, question marks, bewildered, lost",
        
        # Interaction scenarios - work with any subjects
        "being chased by something threatening, running away, pursued, fleeing",
        "chasing after something, pursuing, hunting, going after target",
        "hiding behind something, peeking out, concealed, taking cover",
        "reaching out to grab/catch something, hands extended, grasping",
        "pushing or pulling something heavy, straining, exerting force, effort",
        "climbing upward on something, ascending, scaling, going up",
        "sliding or falling downward, descending, slipping, going down",
        "dancing and moving rhythmically, musical, performance, groove",
        
        # Transformation scenarios - universal changes
        "turning into a robot or machine, mechanical, metallic, cyborg",
        "transforming into a ghost or spirit, ethereal, supernatural, spooky",
        "becoming a superhero with cape and powers, heroic, powerful, epic",
        "aging rapidly into elderly form, old, wrinkled, senior, ancient",
        "becoming young child or baby version, infant, toddler, little kid",
        "morphing into different creature or animal, shapeshifting, metamorphosis",
        "turning to stone or crystal, petrified, hardened, statue, frozen solid",
        "melting like wax or ice cream, dripping, liquefying, dissolving",
        
        # Dramatic event scenarios - universal situations
        "time freezing with everything paused mid-motion, stopped, static, frozen moment",
        "time rewinding backwards, reverse motion, undoing, going back in time",
        "in slow motion, every movement stretched out, dramatic, cinematic",
        "being struck by lightning bolt, electric shock, zapped, electrified, voltage",
        "discovering magical treasure chest, finding gold, surprise, valuable items",
        "stepping through glowing portal or doorway, magical gateway, dimensional travel",
        "trapped inside cage or prison, captured, confined, locked up, imprisoned",
        "breaking free from chains or ropes, escaping, liberation, freedom",
        "wearing different costume or outfit, dressed up, new appearance, disguised",
        "split screen showing before and after comparison, transformation sequence",
    ]

def build_scenarios(caption: str, n: int, scenario_gen=None):
    caption_clean = caption.replace('there is an image of ', '').replace('there is ', '')
    
    # 1. Try to use the project's complex scenario generator first
    if scenario_gen is not None:
        try:
            return scenario_gen.generate(caption_clean, n)
        except Exception:
            pass

    # 2. Fallback to simple transforms
    transforms = default_transforms()
    selected = random.choices(transforms, k=n) 
    scenarios = [f"{caption_clean}, {t}" for t in selected]
    return scenarios

def safe_load_diffusion(model_path_or_id: str, device: str):
    try:
        from diffusers import StableDiffusionXLImg2ImgPipeline
    except Exception:
        raise RuntimeError("Pip install diffusers transformers accelerate safetensors")

    print(f"Loading Diffusion model from: {model_path_or_id}")
    pipe = None
    
    try:
        if os.path.isfile(model_path_or_id):
            # Single file (.bin or .safetensors)
            pipe = StableDiffusionXLImg2ImgPipeline.from_single_file(
                model_path_or_id,
                torch_dtype=torch.float16,
                use_safetensors=model_path_or_id.endswith(".safetensors")
            )
        else:
            # Folder or HF Repo ID
            pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                model_path_or_id,
                torch_dtype=torch.float16,
                use_safetensors=False 
            )

        if device == 'cuda':
            pipe = pipe.to("cuda")
        
        return pipe

    except Exception as e:
        raise RuntimeError(f"Failed to load diffusion pipeline.\nError: {e}")

def generate_image_with_diffusion_safe(scenario: str, diffusion_pipe, output_path: Path, reference_image: Image.Image):
    try:
        prompt = f"{scenario}, high quality, 4k, masterpiece"
        negative_prompt = "blurry, low quality, distorted, ugly, bad anatomy, watermark, text"

        if diffusion_pipe is None:
            return {'status': 'skipped', 'error': 'Diffusion pipeline not available'}

        ref_img = reference_image.convert('RGB')
        ref_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

        out = diffusion_pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=ref_img,
            strength=0.75, 
            num_inference_steps=30,
            guidance_scale=7.5,
        )

        img = out.images[0]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)
        return {'status': 'success', 'image_path': str(output_path)}

    except Exception as e:
        tb = traceback.format_exc()
        return {'status': 'error', 'error': str(e), 'traceback': tb}

def save_reports(all_results, outputs_folder: Path, timestamp: str):
    outputs_folder.mkdir(parents=True, exist_ok=True)
    json_file = outputs_folder / f"pipeline_results_{timestamp}.json"
    
    safe_results = []
    for r in all_results:
        r_copy = r.copy()
        if 'scenarios' in r_copy:
            for s in r_copy['scenarios']:
                if 'generation_result' in s: pass
        safe_results.append(r_copy)

    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(safe_results, f, indent=2, ensure_ascii=False)
    return json_file

def main_cli():
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', '-i', default='../inputs', help='Inputs folder path')
    p.add_argument('--input_image', help='Process a single input image file')
    p.add_argument('--outputs', '-o', default='../outputs', help='Outputs folder path')
    p.add_argument('--scenarios', '-n', type=int, default=3, help='Number of scenarios per image')
    
    # TWO MODEL ARGUMENTS NOW
    p.add_argument('--model', required=True, help='Path to Juggernaut/SDXL model (file or folder)')
    p.add_argument('--blip_model', default=None, help='Path to your TRAINED BLIP model folder')
    
    p.add_argument('--no-gpu', action='store_true', help='Force CPU')
    args = p.parse_args()

    inputs = Path(args.inputs)
    outputs = Path(args.outputs)
    captions_folder = outputs / 'captions'
    scenarios_folder = outputs / 'scenarios'
    generated_images_folder = outputs / 'generated_images'

    images = []
    if args.input_image:
        pth = Path(args.input_image)
        if not pth.exists():
            print(f"Input image not found: {pth}")
            return
        images = [pth]
    else:
        images = get_images_from_folder(inputs)

    if not images:
        print(f'No images found in {inputs}. Use --input_image or add images to inputs folder.')
        return

    device = detect_device(prefer_cuda=not args.no_gpu)
    print(f"Using device: {device}")

    # 1. Load BLIP (Passed the custom model path here)
    try:
        processor, blip_model = load_blip_model(device, args.blip_model)
        print('✓ Caption Model loaded')
    except Exception as e:
        print(f'✗ Caption Model failed: {e}')
        return

    # 2. Load Diffusion
    try:
        diffusion_pipe = safe_load_diffusion(args.model, device)
        print('✓ Diffusion Model loaded')
    except Exception as e:
        print('Warning: Diffusion pipeline failed to load.')
        print(f"Details: {e}")
        diffusion_pipe = None

    # Load Scenario Generator Logic if available
    scenario_gen = None
    if ScenarioGenerator:
        print("Using custom ScenarioGenerator logic.")
        scenario_gen = ScenarioGenerator()

    all_results = []

    for idx, img_path in enumerate(images, 1):
        print(f"\nProcessing {idx}/{len(images)}: {img_path.name}")
        r = {'filename': img_path.name}

        # A. Caption
        try:
            caption = caption_image(img_path, processor, blip_model, device)
            print(f'  Caption: "{caption}"')
            r['caption'] = caption
            
            # Save caption to separate file
            captions_folder.mkdir(parents=True, exist_ok=True)
            caption_file = captions_folder / f"{img_path.stem}_caption.txt"
            caption_file.write_text(caption, encoding='utf-8')
        except Exception as e:
            print(f"  Captioning failed: {e}")
            continue

        # B. Scenarios
        scenarios = build_scenarios(caption, args.scenarios, scenario_gen)
        r['scenarios'] = []
        
        # Save scenarios to separate file
        scenarios_folder.mkdir(parents=True, exist_ok=True)
        scenarios_file = scenarios_folder / f"{img_path.stem}_scenarios.txt"
        scenarios_text = "\n\n".join(f"Scenario {i+1}:\n{s}" for i, s in enumerate(scenarios))
        scenarios_file.write_text(scenarios_text, encoding='utf-8')

        # C. Generate
        original = Image.open(img_path)
        for s_idx, scenario in enumerate(scenarios, 1):
            print(f"  > Scenario {s_idx}: {scenario}")
            ts = datetime.now().strftime('%H%M%S')
            out_name = f"{img_path.stem}_s{s_idx}_{ts}.png"
            out_path = generated_images_folder / out_name

            gen_result = generate_image_with_diffusion_safe(scenario, diffusion_pipe, out_path, original)
            
            if gen_result['status'] == 'success':
                print(f"    ✓ Saved image")
            else:
                print(f"    ✗ Failed: {gen_result.get('error')}")

            r['scenarios'].append({'text': scenario, 'result': gen_result})
        all_results.append(r)

    save_reports(all_results, outputs, datetime.now().strftime('%Y%m%d_%H%M%S'))
    print('\nDone.')

if __name__ == '__main__':
    main_cli()