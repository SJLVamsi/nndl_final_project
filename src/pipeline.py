"""
End-to-End Pipeline for Image Captioning and What-If Scenario Generation
Combines BLIP captioning, BART scenario generation, and evaluation
"""

import json
import torch
from pathlib import Path
from typing import List, Dict, Union
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

from caption_generator import CaptionGenerator
from scenario_generator import ScenarioGenerator
from evaluator import CaptionEvaluator
from config import (
    DATASET_DIR,
    CAPTIONS_DIR,
    SCENARIOS_DIR,
    OUTPUT_DIR
)


class ImageCaptioningPipeline:
    """Complete pipeline for image captioning and scenario generation"""

    def __init__(self, use_finetuned_blip: bool = True):
        """
        Initialize the pipeline

        Args:
            use_finetuned_blip: Whether to use fine-tuned BLIP model
        """
        print("=" * 80)
        print("Initializing Image Captioning & Scenario Generation Pipeline")
        print("=" * 80)

        # Initialize components
        self.caption_generator = CaptionGenerator(use_finetuned=use_finetuned_blip)
        self.scenario_generator = ScenarioGenerator()
        self.evaluator = CaptionEvaluator()

        print("\n✓ Pipeline initialized successfully!")

    def process_image(
        self,
        image: Union[str, Path, Image.Image],
        num_scenarios: int = 3,
        evaluate: bool = False,
        ground_truth: str = None
    ) -> Dict:
        """
        Process a single image through the complete pipeline

        Args:
            image: Image path or PIL Image object
            num_scenarios: Number of what-if scenarios to generate
            evaluate: Whether to evaluate against ground truth
            ground_truth: Ground truth caption for evaluation

        Returns:
            Dictionary with results
        """
        # Generate caption
        caption = self.caption_generator.generate_caption(image)

        # Generate what-if scenarios
        scenarios = self.scenario_generator.generate_multiple_scenarios(
            caption,
            num_scenarios=num_scenarios,
            diverse=True
        )

        # Prepare results
        results = {
            'caption': caption,
            'scenarios': scenarios
        }

        # Evaluate if ground truth is provided
        if evaluate and ground_truth:
            scores = self.evaluator.evaluate(ground_truth, caption)
            results['evaluation'] = scores
            results['ground_truth'] = ground_truth

        return results

    def process_dataset(
        self,
        dataset_path: Union[str, Path] = None,
        num_samples: int = None,
        num_scenarios_per_image: int = 3,
        save_results: bool = True
    ) -> Dict:
        """
        Process entire dataset through the pipeline

        Args:
            dataset_path: Path to dataset (defaults to DATASET_DIR)
            num_samples: Number of samples to process (None = all)
            num_scenarios_per_image: Number of scenarios per image
            save_results: Whether to save results to disk

        Returns:
            Dictionary with aggregated results
        """
        from datasets import load_from_disk

        # Load dataset
        if dataset_path is None:
            dataset_path = DATASET_DIR

        print(f"\nLoading dataset from {dataset_path}...")
        dataset = load_from_disk(str(dataset_path))

        # Determine number of samples
        total_samples = len(dataset['train'])
        if num_samples is None:
            num_samples = total_samples
        else:
            num_samples = min(num_samples, total_samples)

        print(f"Processing {num_samples} samples...")

        # Process samples
        all_results = []
        all_scores = []

        for i in tqdm(range(num_samples), desc="Processing images"):
            sample = dataset['train'][i]
            image = sample['image']
            ground_truth = sample['text']

            # Process image
            result = self.process_image(
                image,
                num_scenarios=num_scenarios_per_image,
                evaluate=True,
                ground_truth=ground_truth
            )

            # Add index
            result['index'] = i
            all_results.append(result)

            # Collect scores
            if 'evaluation' in result:
                all_scores.append(result['evaluation'])

        # Calculate average scores
        avg_scores = {}
        if all_scores:
            for metric in all_scores[0].keys():
                avg_scores[metric] = np.mean([s[metric] for s in all_scores])

        # Prepare final results
        final_results = {
            'num_samples': num_samples,
            'timestamp': datetime.now().isoformat(),
            'average_scores': avg_scores,
            'results': all_results
        }

        # Save results
        if save_results:
            self._save_results(final_results)

        # Print summary
        self._print_summary(final_results)

        return final_results

    def _save_results(self, results: Dict):
        """Save results to JSON file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = OUTPUT_DIR / f"pipeline_results_{timestamp}.json"

        # Convert to serializable format
        serializable_results = {
            'num_samples': results['num_samples'],
            'timestamp': results['timestamp'],
            'average_scores': results['average_scores'],
            'results': [
                {
                    'index': r['index'],
                    'ground_truth': r.get('ground_truth', ''),
                    'caption': r['caption'],
                    'scenarios': r['scenarios'],
                    'evaluation': r.get('evaluation', {})
                }
                for r in results['results']
            ]
        }

        with open(output_file, 'w') as f:
            json.dump(serializable_results, f, indent=2)

        print(f"\n✓ Results saved to: {output_file}")

    def _print_summary(self, results: Dict):
        """Print summary of results"""
        print("\n" + "=" * 80)
        print("Pipeline Execution Summary")
        print("=" * 80)

        print(f"\nProcessed Samples: {results['num_samples']}")
        print(f"Timestamp: {results['timestamp']}")

        if results['average_scores']:
            print("\nAverage Evaluation Scores:")
            print("-" * 80)
            for metric, score in results['average_scores'].items():
                print(f"  {metric:10s}: {score:.4f}")

        print("\n" + "=" * 80)

    def visualize_sample_results(
        self,
        dataset_path: Union[str, Path] = None,
        sample_indices: List[int] = None,
        num_samples: int = 5,
        save_figure: bool = True
    ):
        """
        Visualize results for sample images

        Args:
            dataset_path: Path to dataset
            sample_indices: Specific indices to visualize
            num_samples: Number of random samples if indices not provided
            save_figure: Whether to save the figure
        """
        from datasets import load_from_disk

        # Load dataset
        if dataset_path is None:
            dataset_path = DATASET_DIR

        dataset = load_from_disk(str(dataset_path))

        # Select samples
        if sample_indices is None:
            total = len(dataset['train'])
            sample_indices = np.random.choice(total, min(num_samples, total), replace=False)

        # Process and visualize
        fig, axes = plt.subplots(len(sample_indices), 2, figsize=(15, 5 * len(sample_indices)))
        if len(sample_indices) == 1:
            axes = axes.reshape(1, -1)

        for idx, sample_idx in enumerate(sample_indices):
            sample = dataset['train'][int(sample_idx)]
            image = sample['image']
            ground_truth = sample['text']

            # Process image
            result = self.process_image(
                image,
                num_scenarios=3,
                evaluate=True,
                ground_truth=ground_truth
            )

            # Display image
            if isinstance(image, Image.Image):
                img_array = np.array(image)
            else:
                img_array = image

            axes[idx, 0].imshow(img_array)
            axes[idx, 0].axis('off')
            axes[idx, 0].set_title(f"Sample {sample_idx}", fontsize=12, fontweight='bold')

            # Display text results
            axes[idx, 1].axis('off')

            text_content = f"Ground Truth:\n{ground_truth}\n\n"
            text_content += f"Generated Caption:\n{result['caption']}\n\n"
            text_content += "What-If Scenarios:\n"
            for i, scenario in enumerate(result['scenarios'], 1):
                text_content += f"{i}. {scenario}\n\n"

            if 'evaluation' in result:
                text_content += "Evaluation Scores:\n"
                for metric, score in result['evaluation'].items():
                    text_content += f"  {metric}: {score:.4f}\n"

            axes[idx, 1].text(
                0.05, 0.95, text_content,
                transform=axes[idx, 1].transAxes,
                fontsize=10,
                verticalalignment='top',
                family='monospace',
                wrap=True
            )

        plt.tight_layout()

        if save_figure:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fig_path = OUTPUT_DIR / f"visualization_{timestamp}.png"
            plt.savefig(fig_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Visualization saved to: {fig_path}")

        plt.show()


def main():
    """Main function to run the pipeline"""
    print("=" * 80)
    print("Image Captioning & What-If Scenario Generation Pipeline")
    print("=" * 80)

    # Initialize pipeline
    pipeline = ImageCaptioningPipeline(use_finetuned_blip=True)

    # Process a subset of the dataset
    print("\n" + "=" * 80)
    print("Processing Dataset")
    print("=" * 80)

    results = pipeline.process_dataset(
        num_samples=50,  # Process 50 samples
        num_scenarios_per_image=3,
        save_results=True
    )

    # Visualize some results
    print("\n" + "=" * 80)
    print("Generating Visualizations")
    print("=" * 80)

    pipeline.visualize_sample_results(
        num_samples=5,
        save_figure=True
    )

    print("\n" + "=" * 80)
    print("Pipeline Completed Successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
