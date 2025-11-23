# Usage Guide

This guide provides detailed instructions on how to use the Image Captioning and What-If Scenario Generation pipeline.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train BLIP Model (Optional but Recommended)

Train the BLIP model on the cartoon dataset for better accuracy:

```bash
cd src
python train_blip.py
```

**Training Details:**
- Uses BLIP-large model for highest accuracy
- Fine-tunes on cartoon-blip-captions dataset
- Training takes approximately 2-4 hours on GPU
- Checkpoints saved in `outputs/checkpoints/`
- Best model saved in `outputs/checkpoints/best_model/`

**Training Configuration:**
- Epochs: 5
- Batch size: 8
- Learning rate: 5e-5
- Model: Salesforce/blip-image-captioning-large

### 3. Run the Complete Pipeline

Process the dataset and generate results:

```bash
cd src
python pipeline.py
```

This will:
- Load the trained BLIP model (or pretrained if not trained)
- Generate captions for 50 sample images
- Generate 3 what-if scenarios per image
- Evaluate captions against ground truth
- Save results and visualizations

### 4. Use Individual Components

#### Caption Generation Only

```python
from caption_generator import CaptionGenerator
from PIL import Image

# Initialize generator
generator = CaptionGenerator(use_finetuned=True)

# Load image
image = Image.open("your_image.jpg")

# Generate caption
caption = generator.generate_caption(image)
print(f"Caption: {caption}")
```

#### What-If Scenario Generation

```python
from scenario_generator import ScenarioGenerator

# Initialize generator
generator = ScenarioGenerator()

# Generate scenarios
caption = "a cat sitting on a red chair"
scenarios = generator.generate_multiple_scenarios(caption, num_scenarios=3)

for i, scenario in enumerate(scenarios, 1):
    print(f"{i}. {scenario}")
```

#### Evaluation Metrics

```python
from evaluator import CaptionEvaluator

# Initialize evaluator
evaluator = CaptionEvaluator()

# Evaluate caption
ground_truth = "a cat sitting on a chair"
generated = "a cat on a red chair"

scores = evaluator.evaluate(ground_truth, generated)
for metric, score in scores.items():
    print(f"{metric}: {score:.4f}")
```

## Advanced Usage

### Custom Training Parameters

Edit `src/config.py` to customize training:

```python
TRAINING_CONFIG = {
    "num_epochs": 10,           # Increase for better results
    "batch_size": 16,           # Adjust based on GPU memory
    "learning_rate": 1e-5,      # Lower for more stable training
    # ... other parameters
}
```

### Generate Multiple Caption Variations

```python
from caption_generator import CaptionGenerator

generator = CaptionGenerator()
image = "your_image.jpg"

# Generate with confidence estimation
result = generator.generate_with_confidence(image, num_samples=5)

print(f"Best Caption: {result['caption']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Alternatives: {result['alternatives']}")
```

### Structured Scenario Generation

```python
from scenario_generator import ScenarioGenerator

generator = ScenarioGenerator()
caption = "a peaceful landscape"

# Generate scenarios by type
scenarios = generator.generate_structured_scenarios(caption)

for trans_type, scenario in scenarios.items():
    print(f"\n{trans_type.upper()}:")
    print(scenario)
```

### Batch Processing

```python
from caption_generator import CaptionGenerator
from PIL import Image
import glob

generator = CaptionGenerator()

# Get all images
image_paths = glob.glob("images/*.jpg")
images = [Image.open(path) for path in image_paths]

# Generate captions in batches
captions = generator.generate_captions_batch(images, batch_size=8)

for path, caption in zip(image_paths, captions):
    print(f"{path}: {caption}")
```

### Custom Pipeline Processing

```python
from pipeline import ImageCaptioningPipeline

# Initialize pipeline
pipeline = ImageCaptioningPipeline(use_finetuned_blip=True)

# Process specific samples
results = pipeline.process_dataset(
    num_samples=100,              # Process 100 images
    num_scenarios_per_image=5,    # Generate 5 scenarios each
    save_results=True             # Save to JSON
)

# Visualize results
pipeline.visualize_sample_results(
    num_samples=10,
    save_figure=True
)
```

## Output Files

### Training Outputs

- `outputs/checkpoints/checkpoint-epoch-{N}/` - Checkpoints for each epoch
- `outputs/checkpoints/best_model/` - Best model based on validation loss
- `outputs/checkpoints/training_history.json` - Training metrics over time

### Pipeline Outputs

- `outputs/pipeline_results_{timestamp}.json` - Complete results with:
  - Generated captions
  - What-if scenarios
  - Evaluation scores
  - Ground truth captions

- `outputs/visualization_{timestamp}.png` - Visual comparison of:
  - Original images
  - Ground truth vs generated captions
  - What-if scenarios
  - Evaluation metrics

## Performance Tips

### For Training

1. **GPU Acceleration**: Ensure CUDA is available for faster training
2. **Mixed Precision**: Enabled by default with `fp16=True`
3. **Batch Size**: Increase if you have more GPU memory
4. **Gradient Accumulation**: Effectively doubles batch size without more memory

### For Inference

1. **Batch Processing**: Use `generate_captions_batch()` for multiple images
2. **Model Loading**: Load model once and reuse for multiple inferences
3. **Image Preprocessing**: Ensure images are RGB format

## Troubleshooting

### CUDA Out of Memory

Reduce batch size in `config.py`:
```python
TRAINING_CONFIG = {
    "batch_size": 4,  # Reduce from 8
}
```

### Slow Training

Enable mixed precision (should be enabled by default):
```python
TRAINING_CONFIG = {
    "fp16": True,
}
```

### Poor Caption Quality

1. Train for more epochs
2. Use BLIP-large instead of BLIP-base
3. Fine-tune on domain-specific data

## Example Workflow

### Complete End-to-End Example

```python
# 1. Train the model
import subprocess
subprocess.run(["python", "train_blip.py"])

# 2. Initialize pipeline
from pipeline import ImageCaptioningPipeline
pipeline = ImageCaptioningPipeline(use_finetuned_blip=True)

# 3. Process dataset
results = pipeline.process_dataset(num_samples=100)

# 4. Visualize results
pipeline.visualize_sample_results(num_samples=10)

# 5. Process custom image
from PIL import Image
image = Image.open("my_image.jpg")
result = pipeline.process_image(image, num_scenarios=5)

print(f"Caption: {result['caption']}")
print("\nWhat-If Scenarios:")
for i, scenario in enumerate(result['scenarios'], 1):
    print(f"{i}. {scenario}")
```

## Citation

If you use this code, please cite the original papers:

```bibtex
@article{li2022blip,
  title={BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation},
  author={Li, Junnan and Li, Dongxu and Xiong, Caiming and Hoi, Steven},
  journal={arXiv preprint arXiv:2201.12086},
  year={2022}
}

@article{lewis2019bart,
  title={BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension},
  author={Lewis, Mike and Liu, Yinhan and Goyal, Naman and Ghazvininejad, Marjan and Mohamed, Abdelrahman and Levy, Omer and Stoyanov, Ves and Zettlemoyer, Luke},
  journal={arXiv preprint arXiv:1910.13461},
  year={2019}
}
```
