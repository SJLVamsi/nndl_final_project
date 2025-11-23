# Architecture & Model Details

## Overview

This project implements a complete multimodal neural network pipeline combining:
1. **BLIP** for image captioning (Image → Text)
2. **BART** for what-if scenario generation (Text → Text)
3. **Evaluation metrics** for quantitative assessment

## Model Architecture

### 1. BLIP (Bootstrapping Language-Image Pre-training)

**Model**: `Salesforce/blip-image-captioning-large`

#### Architecture Components:

```
┌─────────────────────────────────────────────────────────────┐
│                    BLIP Architecture                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Input Image (384x384)                                       │
│         ↓                                                    │
│  ┌──────────────────┐                                        │
│  │ Vision Transformer│                                       │
│  │ (ViT-Large)      │  ← Visual feature extraction          │
│  └──────────────────┘                                        │
│         ↓                                                    │
│  Image Features (768-dim)                                    │
│         ↓                                                    │
│  ┌──────────────────┐                                        │
│  │ Cross-Attention  │  ← Fuses vision & language            │
│  │ Transformer      │                                        │
│  └──────────────────┘                                        │
│         ↓                                                    │
│  ┌──────────────────┐                                        │
│  │ Decoder          │  ← Generates caption tokens           │
│  │ (Transformer)    │                                        │
│  └──────────────────┘                                        │
│         ↓                                                    │
│  Caption Text                                                │
└─────────────────────────────────────────────────────────────┘
```

#### Key Features:
- **Vision Transformer (ViT)**:
  - Splits image into patches (16x16)
  - Processes patches with self-attention
  - Extracts rich visual features

- **Cross-Modal Encoder**:
  - Fuses image features with text embeddings
  - Learns joint vision-language representations

- **Text Decoder**:
  - Auto-regressive generation
  - Beam search for better quality
  - Attention over image features

#### Parameters:
- Total parameters: ~250M
- Image encoder: ViT-Large (307M patches → 768-dim features)
- Text decoder: 12-layer Transformer
- Vocabulary: 30,522 tokens

### 2. BART (Bidirectional and Auto-Regressive Transformer)

**Model**: `facebook/bart-large`

#### Architecture Components:

```
┌─────────────────────────────────────────────────────────────┐
│                    BART Architecture                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Input Caption                                               │
│         ↓                                                    │
│  ┌──────────────────┐                                        │
│  │ Encoder          │                                        │
│  │ (12 layers)      │  ← Bidirectional context encoding     │
│  │                  │                                        │
│  │ Self-Attention   │                                        │
│  │ + FFN            │                                        │
│  └──────────────────┘                                        │
│         ↓                                                    │
│  Encoded Representations                                     │
│         ↓                                                    │
│  ┌──────────────────┐                                        │
│  │ Decoder          │                                        │
│  │ (12 layers)      │  ← Auto-regressive generation         │
│  │                  │                                        │
│  │ Self-Attention   │                                        │
│  │ Cross-Attention  │  ← Attends to encoder                 │
│  │ + FFN            │                                        │
│  └──────────────────┘                                        │
│         ↓                                                    │
│  What-If Scenario                                            │
└─────────────────────────────────────────────────────────────┘
```

#### Key Features:
- **Bidirectional Encoder**:
  - Processes entire input simultaneously
  - Full context understanding
  - Rich semantic representations

- **Auto-regressive Decoder**:
  - Generates output token-by-token
  - Cross-attention to encoder states
  - Maintains coherent narratives

- **Denoising Pre-training**:
  - Trained to reconstruct corrupted text
  - Robust to variations
  - Creative generation capability

#### Parameters:
- Total parameters: ~406M
- Encoder: 12 layers, 1024 hidden size
- Decoder: 12 layers, 1024 hidden size
- Vocabulary: 50,265 tokens

## Pipeline Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                     Complete Pipeline Flow                         │
└────────────────────────────────────────────────────────────────────┘

     Input Image
         │
         ↓
    ┌────────────────┐
    │  Preprocessing  │  ← Resize to 384x384, RGB conversion
    └────────────────┘
         │
         ↓
    ┌────────────────┐
    │  BLIP Encoder  │  ← Vision Transformer extracts features
    └────────────────┘
         │
         ↓
    ┌────────────────┐
    │  BLIP Decoder  │  ← Generate caption with beam search
    └────────────────┘
         │
         ↓
      Caption Text
         │
         ├──────────────────────┐
         │                      │
         ↓                      ↓
    ┌────────────┐        ┌──────────┐
    │ Evaluation │        │   BART   │  ← Generate scenarios
    │  Metrics   │        │ Encoder  │
    └────────────┘        └──────────┘
         │                      │
         ↓                      ↓
      Scores            ┌──────────┐
    (BLEU, etc.)        │   BART   │
                        │ Decoder  │
                        └──────────┘
                             │
                             ↓
                       What-If Scenarios
```

## Training Strategy

### Fine-tuning BLIP

**Objective**: Adapt pretrained BLIP to cartoon domain

**Training Process**:

1. **Data Preparation**:
   - Dataset: Norod78/cartoon-blip-captions (3,141 images)
   - Split: 90% train, 10% validation
   - Images: Resized to 384×384, RGB format

2. **Loss Function**:
   - Cross-entropy loss for caption generation
   - Teacher forcing during training
   - Formula: `L = -∑ log P(w_t | w_<t, I)`
     where w_t is target token, I is image

3. **Optimization**:
   - Optimizer: AdamW
   - Learning rate: 5e-5 with linear warmup
   - Weight decay: 0.01
   - Gradient clipping: max_norm=1.0

4. **Training Hyperparameters**:
   ```python
   {
       "num_epochs": 5,
       "batch_size": 8,
       "gradient_accumulation_steps": 2,  # Effective batch = 16
       "learning_rate": 5e-5,
       "warmup_steps": 500,
       "fp16": True  # Mixed precision for speed
   }
   ```

5. **Augmentation**:
   - No augmentation (BLIP processor handles preprocessing)
   - Maintains image quality for cartoon features

### BART Usage (No Fine-tuning)

**Approach**: Zero-shot creative generation

**Prompt Engineering**:
```python
templates = [
    "What if {caption}, but instead it was {change}?",
    "Imagine {caption}. Now imagine if {change}.",
    "Transform this scene: {caption}. Make it so that {change}."
]

transformations = {
    "location": ["in space", "underwater", "on mountain"],
    "weather": ["during storm", "at sunset", "in rain"],
    "style": ["anime style", "watercolor", "cyberpunk"],
    ...
}
```

## Generation Parameters

### Caption Generation (BLIP)

```python
{
    "max_length": 50,          # Maximum caption length
    "min_length": 10,          # Minimum caption length
    "num_beams": 5,            # Beam search width
    "temperature": 1.0,        # Sampling temperature
    "top_k": 50,               # Top-k sampling
    "top_p": 0.95,             # Nucleus sampling
    "repetition_penalty": 1.2  # Prevent repetition
}
```

**Beam Search**:
- Maintains top-5 hypotheses
- Balances quality vs diversity
- Length normalization applied

### Scenario Generation (BART)

```python
{
    "max_length": 100,         # Longer for detailed scenarios
    "min_length": 20,
    "num_beams": 5,
    "temperature": 1.2,        # Higher for creativity
    "top_k": 50,
    "top_p": 0.95,
    "repetition_penalty": 1.3,  # Strong repetition penalty
    "num_return_sequences": 3   # Multiple scenarios
}
```

## Evaluation Metrics

### 1. BLEU (Bilingual Evaluation Understudy)

**Formula**:
```
BLEU = BP × exp(∑_{n=1}^N w_n log p_n)
```

Where:
- `p_n`: n-gram precision
- `w_n`: weight (typically 1/4 for n=1,2,3,4)
- `BP`: brevity penalty = exp(1 - r/c) if c < r

**Interpretation**:
- Range: 0-1 (higher is better)
- BLEU-4 most commonly reported
- Measures n-gram overlap

### 2. METEOR (Metric for Evaluation of Translation with Explicit ORdering)

**Formula**:
```
METEOR = F_mean × (1 - Penalty)
F_mean = (P × R) / (α × P + (1-α) × R)
```

Where:
- `P`: Unigram precision
- `R`: Unigram recall
- `α`: Weight for recall (0.9)

**Advantages**:
- Considers synonyms
- Handles word order
- More semantic than BLEU

### 3. ROUGE-L (Recall-Oriented Understudy for Gisting Evaluation)

**Formula**:
```
ROUGE-L = F1_LCS = (2 × P_lcs × R_lcs) / (P_lcs + R_lcs)
```

Where:
- `LCS`: Longest Common Subsequence
- `P_lcs`: LCS-based precision
- `R_lcs`: LCS-based recall

**Features**:
- Captures sentence-level structure
- Order-aware matching
- Robust to paraphrasing

### 4. CIDEr (Consensus-based Image Description Evaluation)

**Simplified Formula**:
```
CIDEr = (1/N) ∑_{n=1}^N CIDEr_n
CIDEr_n = cosine_similarity(TF-IDF_ref, TF-IDF_cand)
```

**Features**:
- TF-IDF weighting
- Emphasizes important words
- Designed for image captioning

## Neural Network Concepts Applied

### 1. Attention Mechanisms

**Self-Attention** (in ViT and BART):
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

**Cross-Attention** (BLIP decoder):
```
CrossAttn(Q_text, K_img, V_img) = softmax(Q_text K_img^T / √d_k) V_img
```

### 2. Transfer Learning

- **Pretrained weights**: Models trained on massive datasets
- **Fine-tuning**: Adapt to specific domain (cartoons)
- **Feature reuse**: Lower layers → general features, Upper layers → task-specific

### 3. Multimodal Learning

- **Vision modality**: CNN/ViT features
- **Language modality**: Transformer embeddings
- **Fusion**: Cross-attention, concatenation, gating

### 4. Encoder-Decoder Architecture

- **Encoder**: Compress input to latent representation
- **Decoder**: Generate output from latent space
- **Bottleneck**: Forces meaningful compression

## Performance Optimization

### 1. Mixed Precision Training (FP16)

```python
# Reduces memory by 2x, speeds up by 2-3x
with torch.cuda.amp.autocast():
    outputs = model(inputs)
    loss = outputs.loss
```

### 2. Gradient Accumulation

```python
# Simulates larger batch size
for i, batch in enumerate(dataloader):
    loss = model(batch).loss / accumulation_steps
    loss.backward()

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 3. Batch Processing

```python
# Process multiple images simultaneously
images = [img1, img2, img3, ...]
captions = model.generate_batch(images)  # Much faster than loop
```

## Why This Approach Achieves High Accuracy

1. **Large-Scale Pretraining**:
   - BLIP trained on 129M image-text pairs
   - BART trained on 160GB text corpus
   - Rich prior knowledge

2. **State-of-the-Art Architectures**:
   - Vision Transformer > CNNs for global context
   - Transformer decoder > RNNs for long-range dependencies

3. **Domain Adaptation**:
   - Fine-tuning on cartoon dataset
   - Learns cartoon-specific features
   - Improves caption quality

4. **Optimized Generation**:
   - Beam search finds better sequences
   - Temperature/top-k balance quality and diversity
   - Repetition penalty prevents degeneration

5. **Multimodal Fusion**:
   - Cross-attention integrates vision and language
   - Joint embedding space
   - Better than unimodal approaches

## Comparison with Alternatives

| Approach | Accuracy | Speed | Creativity | Resource |
|----------|----------|-------|------------|----------|
| BLIP-Large (ours) | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ | High |
| BLIP-Base | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ | Medium |
| CNN+LSTM | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | Low |
| CLIP+GPT | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ | Very High |

**Our choice (BLIP-Large)**: Best balance of accuracy, efficiency, and quality
