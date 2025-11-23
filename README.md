# Neural Networks and Deep Learning - End Semester Project

## Project Title: Multimodal Neural Network Pipeline for Image Captioning and Hypothetical Scenario Generation

---

## 🎯 Project Overview

This project demonstrates a complete multimodal neural network pipeline that combines vision and language understanding:

**Pipeline Flow:**
```
Image → BLIP (Caption) → BART (What-If Scenario) → Gemini API (Image Generation)
```

### Complete Workflow:
1. **Input Image** → BLIP generates descriptive caption
2. **Caption** → BART generates hypothetical "what-if" scenarios
3. **Scenario** → Gemini API generates new image based on the hypothetical scenario
4. **Fine-Tuning** → Improve BLIP/BART on custom dataset
5. **Evaluation** → Measure performance using standard metrics

---

## 🧠 Models & Transformers Used

### 1. BLIP (Bootstrapping Language-Image Pretraining)
- **Backbone**: Vision Transformer (ViT) → extracts image features
- **Decoder**: Transformer decoder → generates captions
- **Purpose**: ✅ Image Captioning (Multimodal: Image → Text)
- **Architecture**: Combines vision and language understanding

### 2. BART (Bidirectional and Auto-Regressive Transformer)
- **Architecture**: Pure Transformer encoder–decoder for text
- **Pretraining**: Text generation, summarization, reasoning tasks
- **Purpose**: ✅ What-if Scenario Generation
- **Capability**: Generates hypothetical variations of scenes

### 3. Gemini API (LLM for Image Generation)
- **Purpose**: ✅ Generate images from hypothetical scenarios
- **Integration**: Takes BART output and creates visual representation
- **Closes the Loop**: Text → Image generation

---

## 📚 Neural Network Concepts Applied

### Core Concepts:
1. **CNN/ViT** → Visual feature extraction from images
2. **Transformers** → Attention-based sequence modeling
3. **Encoder–Decoder Models** → Mapping inputs (images/text) to outputs (captions/hypotheticals)
4. **Transfer Learning** → Fine-tuning pretrained models on smaller datasets
5. **Multimodal Learning** → Combining vision and language modalities
6. **Attention Mechanisms** → Self-attention and cross-attention in transformers

---

## 🔬 Deep Learning Tasks

### Task 1: Image Captioning (BLIP)
- **Type**: Multimodal (Image → Text)
- **Learning**: Supervised learning on paired datasets (image + caption)
- **Input**: Image features from Vision Transformer
- **Output**: Natural language caption describing the image

### Task 2: What-if Scenario Generation (BART)
- **Type**: Text-to-Text generation
- **Input**: Caption / scene description
- **Output**: Modified hypothetical caption
- **Capability**: Demonstrates reasoning capability of neural networks
- **Examples**: 
  - Original: "A cat sitting on a chair"
  - What-if: "What if the cat was standing on a table?"

### Task 3: Image Generation (Gemini API)
- **Type**: Text-to-Image generation
- **Input**: Hypothetical scenario from BART
- **Output**: Generated image representing the scenario
- **Purpose**: Visual representation of AI-generated hypothetical scenarios

---

## 🎓 Why This Fits NNDL Course

1. **Transformer Architectures**: Demonstrates ViT + BART transformers in action
2. **Multimodal Neural Networks**: Combines vision + language → advanced AI
3. **Transfer Learning**: Applies fine-tuning techniques in Google Colab
4. **End-to-End Pipeline**: From perception (image understanding) → reasoning (what-if) → generation (new images)
5. **State-of-the-Art Models**: Uses current industry-standard architectures
6. **Practical Application**: Real-world use case of neural networks

---

## 📊 Evaluation Metrics

### Image Captioning Metrics:
- **BLEU** (Bilingual Evaluation Understudy): Measures n-gram overlap
- **METEOR**: Considers synonyms and stemming
- **CIDEr**: Consensus-based Image Description Evaluation
- **ROUGE**: Recall-oriented evaluation

### What-if Scenario Evaluation:
- **Logical Consistency**: Does the scenario make sense?
- **Diversity**: How varied are the generated scenarios?
- **Creativity**: Quality of hypothetical variations
- **Coherence**: Grammatical and semantic correctness

### Image Generation Evaluation:
- **Visual Quality**: Clarity and realism of generated images
- **Semantic Alignment**: Does image match the scenario?
- **Consistency**: Maintains context from original input

---

## 🛠️ Implementation Pipeline

### Step 1: Setup & Data Preparation
```python
# Load cartoon-blip-captions dataset
from datasets import load_from_disk
dataset = load_from_disk("cartoon_blip_dataset")
```

### Step 2: Image Captioning with BLIP
```python
# Input: Image
# Process: BLIP model inference
# Output: Generated caption
```

### Step 3: What-If Scenario Generation with BART
```python
# Input: Caption from BLIP
# Process: BART text generation with prompt engineering
# Output: Hypothetical scenario
```

### Step 4: Image Generation with Gemini API
```python
# Input: What-if scenario from BART
# Process: Gemini API text-to-image generation
# Output: Generated image visualizing the scenario
```

### Step 5: Fine-Tuning (Optional)
- Fine-tune BLIP on custom image-caption pairs
- Fine-tune BART on scenario generation task
- Improve model performance on specific domain

### Step 6: Evaluation
- Calculate BLEU, METEOR, CIDEr scores
- Qualitative analysis of what-if scenarios
- Visual quality assessment of generated images

---

## 📁 Dataset

**Source**: [Norod78/cartoon-blip-captions](https://huggingface.co/datasets/Norod78/cartoon-blip-captions)

**Details**:
- **Split**: train
- **Number of samples**: 3,141 images
- **Features**: 
  - `image`: Cartoon image data
  - `text`: BLIP-generated captions

**Location**: `cartoon_blip_dataset/`

---

## 💻 Technologies & Libraries

- **Python 3.13+**
- **PyTorch** / **TensorFlow**
- **Transformers (Hugging Face)**
- **BLIP Model**: Salesforce BLIP
- **BART Model**: Facebook BART
- **Gemini API**: Google Generative AI
- **Datasets**: Hugging Face datasets library
- **Evaluation**: NLTK, pycocoevalcap

---

## 🚀 Quick Start (Web Application)

This project now includes a full-stack web application to easily interact with the models.

### 1. Install Dependencies

First, install the required Python packages for the backend:
```bash
# It is recommended to use a virtual environment
# python -m venv venv
# source venv/bin/activate  (or .\venv\Scripts\activate on Windows)

pip install -r requirements.txt
```

Next, install the Node.js dependencies for the frontend:
```bash
cd frontend
npm install
cd ..
```

### 2. Set Environment Variables (Optional but Recommended)

To get the best results, the models need access to certain API keys or cached models. Create a `.env` file in the root directory and add any necessary keys, for example:
```
# Not currently used by the web app, but good practice for other scripts
# GEMINI_API_KEY="your_google_api_key"
```

### 3. Run the Application

The application consists of a Python backend and a React frontend. You need to run them in separate terminals.

**Terminal 1: Start the Backend API**
```bash
uvicorn src.api:app --reload --port 8000
```
The backend server will start on `http://localhost:8000`. The models will be loaded into memory, which may take a minute.

**Terminal 2: Start the Frontend**
```bash
cd frontend
npm start
```
The frontend development server will start, and your browser should automatically open to `http://localhost:3000`.

You can now use the web interface to upload an image and generate scenarios.

---

## 📦 Building for Production

To create a production build of the frontend:
```bash
cd frontend
npm run build
```
The optimized static files will be placed in the `frontend/build` directory. The FastAPI backend is pre-configured to serve these files, so you can run the backend on its own to serve the entire application.

---

## 📌 One-Line Summary for Viva

> *"We use BLIP (Vision Transformer + language decoder) for image captioning, BART (transformer encoder–decoder) for generating 'what-if' scenarios, and Gemini API for image generation, applying core NNDL concepts like transformers, transfer learning, multimodal learning, and end-to-end neural pipelines."*

---

## 🎯 Key Takeaways

1. ✅ **Multimodal Learning**: Integrates vision and language understanding
2. ✅ **Transformer Architecture**: Uses state-of-the-art attention mechanisms
3. ✅ **Transfer Learning**: Leverages pretrained models for efficient training
4. ✅ **Reasoning Capability**: Demonstrates AI's ability to generate hypotheticals
5. ✅ **Complete Pipeline**: From image understanding to scenario generation to visualization
6. ✅ **Practical Evaluation**: Uses standard metrics for quantitative assessment
7. ✅ **Generative AI**: Incorporates latest LLM technology (Gemini) for image synthesis

---

## 📝 Project Structure

```
nndl_end_sem/
├── README.md                          # This file
├── cartoon_blip_dataset/              # Downloaded dataset
│   ├── train/
│   │   ├── data-00000-of-00001.arrow
│   │   ├── dataset_info.json
│   │   └── state.json
│   └── dataset_dict.json
├── download_dataset.py                # Dataset download script
├── download_v2.py                     # Verbose download script
├── notebooks/                         # Jupyter notebooks (to be added)
│   ├── 01_data_exploration.ipynb
│   ├── 02_blip_captioning.ipynb
│   ├── 03_bart_scenarios.ipynb
│   ├── 04_gemini_generation.ipynb
│   └── 05_evaluation.ipynb
├── src/                               # Source code (to be added)
│   ├── caption_generator.py
│   ├── scenario_generator.py
│   ├── image_generator.py
│   └── evaluator.py
└── outputs/                           # Generated outputs (to be added)
    ├── captions/
    ├── scenarios/
    └── generated_images/
```

---

## 🔗 References

- **BLIP Paper**: [BLIP: Bootstrapping Language-Image Pre-training](https://arxiv.org/abs/2201.12086)
- **BART Paper**: [BART: Denoising Sequence-to-Sequence Pre-training](https://arxiv.org/abs/1910.13461)
- **Vision Transformer**: [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)
- **Gemini API**: [Google AI Gemini](https://ai.google.dev/)
- **Dataset**: [Cartoon BLIP Captions on Hugging Face](https://huggingface.co/datasets/Norod78/cartoon-blip-captions)

---

## 👥 Contributors

- **Project**: NNDL End Semester Project
- **Date**: November 2025

---

## 📄 License

This project is for educational purposes as part of the Neural Networks and Deep Learning course.
