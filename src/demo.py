"""
Demo script to test the complete pipeline with pretrained models
No training required - uses pretrained BLIP and BART models
"""

import sys
from pathlib import Path
import torch
from datasets import load_from_disk
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from caption_generator import CaptionGenerator
from scenario_generator import ScenarioGenerator
from evaluator import CaptionEvaluator
from config import DATASET_DIR, OUTPUT_DIR


def demo_caption_generation():
    """Demo caption generation"""
    print("\n" + "=" * 80)
    print("DEMO 1: Image Caption Generation with BLIP")
    print("=" * 80)

    # Initialize generator (uses pretrained model)
    print("\nInitializing caption generator...")
    generator = CaptionGenerator(use_finetuned=False)  # Use pretrained

    # Load sample from dataset
    print(f"Loading sample from dataset...")
    dataset = load_from_disk(str(DATASET_DIR))
    sample_idx = 0
    sample = dataset['train'][sample_idx]
    image = sample['image']
    ground_truth = sample['text']

    # Generate caption
    print("\nGenerating caption...")
    caption = generator.generate_caption(image)

    # Display results
    print("\n" + "-" * 80)
    print(f"Ground Truth Caption: {ground_truth}")
    print(f"Generated Caption:    {caption}")
    print("-" * 80)

    # Evaluate
    evaluator = CaptionEvaluator()
    scores = evaluator.evaluate(ground_truth, caption)

    print("\nEvaluation Scores:")
    for metric, score in scores.items():
        print(f"  {metric:10s}: {score:.4f}")

    return image, caption


def demo_scenario_generation(caption):
    """Demo what-if scenario generation"""
    print("\n" + "=" * 80)
    print("DEMO 2: What-If Scenario Generation with BART")
    print("=" * 80)

    # Initialize generator
    print("\nInitializing scenario generator...")
    generator = ScenarioGenerator()

    # Generate multiple scenarios
    print(f"\nGenerating what-if scenarios for: '{caption}'")
    scenarios = generator.generate_multiple_scenarios(caption, num_scenarios=5, diverse=True)

    print("\n" + "-" * 80)
    print("Generated What-If Scenarios:")
    print("-" * 80)
    for i, scenario in enumerate(scenarios, 1):
        print(f"\n{i}. {scenario}")
    print("-" * 80)

    return scenarios


def demo_structured_scenarios(caption):
    """Demo structured scenario generation by type"""
    print("\n" + "=" * 80)
    print("DEMO 3: Structured What-If Scenarios by Type")
    print("=" * 80)

    generator = ScenarioGenerator()

    print(f"\nGenerating structured scenarios for: '{caption}'")
    print("\nThis generates different types of transformations:")

    # Get transformation types
    trans_types = ['location', 'weather', 'style', 'emotion']

    print("\n" + "-" * 80)
    for trans_type in trans_types:
        scenario = generator.generate_scenario(caption, transformation_type=trans_type)
        print(f"\n{trans_type.upper()}:")
        print(f"  {scenario}")
    print("-" * 80)


def demo_batch_processing():
    """Demo batch processing of multiple images"""
    print("\n" + "=" * 80)
    print("DEMO 4: Batch Processing Multiple Images")
    print("=" * 80)

    # Initialize generator
    generator = CaptionGenerator(use_finetuned=False)

    # Load multiple samples
    print("\nLoading samples from dataset...")
    dataset = load_from_disk(str(DATASET_DIR))
    num_samples = 5

    images = []
    ground_truths = []

    for i in range(num_samples):
        sample = dataset['train'][i]
        images.append(sample['image'])
        ground_truths.append(sample['text'])

    # Generate captions in batch
    print(f"Generating captions for {num_samples} images...")
    captions = generator.generate_captions_batch(images, batch_size=4)

    # Display results
    print("\n" + "-" * 80)
    print("Batch Processing Results:")
    print("-" * 80)

    evaluator = CaptionEvaluator()
    total_bleu4 = 0

    for i, (gt, gen) in enumerate(zip(ground_truths, captions), 1):
        scores = evaluator.evaluate(gt, gen)
        bleu4 = scores['BLEU-4']
        total_bleu4 += bleu4

        print(f"\nImage {i}:")
        print(f"  Ground Truth: {gt}")
        print(f"  Generated:    {gen}")
        print(f"  BLEU-4:       {bleu4:.4f}")

    avg_bleu4 = total_bleu4 / num_samples
    print("\n" + "-" * 80)
    print(f"Average BLEU-4 Score: {avg_bleu4:.4f}")
    print("-" * 80)


def demo_visualization():
    """Demo visualization of results"""
    print("\n" + "=" * 80)
    print("DEMO 5: Visualization of Results")
    print("=" * 80)

    # Initialize components
    caption_gen = CaptionGenerator(use_finetuned=False)
    scenario_gen = ScenarioGenerator()
    evaluator = CaptionEvaluator()

    # Load samples
    dataset = load_from_disk(str(DATASET_DIR))
    num_samples = 3

    # Create figure
    fig, axes = plt.subplots(num_samples, 2, figsize=(15, 5 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    print(f"\nProcessing {num_samples} samples for visualization...")

    for idx in range(num_samples):
        sample = dataset['train'][idx]
        image = sample['image']
        ground_truth = sample['text']

        # Generate caption and scenarios
        caption = caption_gen.generate_caption(image)
        scenarios = scenario_gen.generate_multiple_scenarios(caption, num_scenarios=3)
        scores = evaluator.evaluate(ground_truth, caption)

        # Display image
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image

        axes[idx, 0].imshow(img_array)
        axes[idx, 0].axis('off')
        axes[idx, 0].set_title(f"Sample {idx + 1}", fontsize=14, fontweight='bold')

        # Display text results
        axes[idx, 1].axis('off')

        text_content = f"GROUND TRUTH:\n{ground_truth}\n\n"
        text_content += f"GENERATED CAPTION:\n{caption}\n\n"
        text_content += "WHAT-IF SCENARIOS:\n"
        for i, scenario in enumerate(scenarios, 1):
            text_content += f"{i}. {scenario[:100]}{'...' if len(scenario) > 100 else ''}\n"

        text_content += f"\nEVALUATION:\n"
        text_content += f"BLEU-4: {scores['BLEU-4']:.3f} | "
        text_content += f"METEOR: {scores['METEOR']:.3f} | "
        text_content += f"ROUGE-L: {scores['ROUGE-L']:.3f}"

        axes[idx, 1].text(
            0.05, 0.95, text_content,
            transform=axes[idx, 1].transAxes,
            fontsize=9,
            verticalalignment='top',
            family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3)
        )

    plt.tight_layout()

    # Save figure
    output_path = OUTPUT_DIR / "demo_visualization.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {output_path}")

    # Show plot
    try:
        plt.show()
    except:
        print("  (Display not available in this environment)")


def main():
    """Main demo function"""
    print("=" * 80)
    print("IMAGE CAPTIONING & WHAT-IF SCENARIO GENERATION DEMO")
    print("=" * 80)
    print("\nThis demo showcases the complete pipeline using pretrained models.")
    print("No training required!")
    print("\nNote: First run will download pretrained models (~1-2 GB)")
    print("=" * 80)

    # Check if dataset exists
    if not DATASET_DIR.exists():
        print("\n❌ Error: Dataset not found!")
        print(f"Expected location: {DATASET_DIR}")
        print("\nPlease run: python download_dataset.py")
        sys.exit(1)

    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nUsing device: {device.upper()}")

    if device == "cpu":
        print("⚠️  Warning: Running on CPU. This will be slower.")
        print("   For better performance, use a GPU.")

    try:
        # Run demos
        image, caption = demo_caption_generation()
        demo_scenario_generation(caption)
        demo_structured_scenarios(caption)
        demo_batch_processing()
        demo_visualization()

        # Summary
        print("\n" + "=" * 80)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("\nNext Steps:")
        print("  1. Train BLIP model for better accuracy: python train_blip.py")
        print("  2. Run full pipeline: python pipeline.py")
        print("  3. See USAGE.md for more examples")
        print("\n" + "=" * 80)

    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
