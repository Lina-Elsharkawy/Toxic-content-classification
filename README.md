<<<<<<< HEAD
# Cellula Task 1 — Multimodal Toxic Content Classifier

This project satisfies the assignment flow:

- direct text input → DistilBERT fine-tuned with LoRA;
- uploaded image → BLIP-2 caption in `imagecaption.py` → the same text classifier;
- automatic CSV storage after every successful submission;
- complete database viewer inside Streamlit.

## Project structure

```text
app.py                  Streamlit interface
classifier.py           DistilBERT + LoRA inference
imagecaption.py         BLIP-2 image captioning
preprocessing.py        minimal safe input normalization
database.py             automatic CSV append/read operations
config.py               paths, labels, and model settings
evaluate_model.py       optional Jigsaw test evaluation
train_lora.py           full LoRA training implementation
train_model.py          compatibility wrapper for train_lora.py
models/
  final_distilbert_lora/
    final_adapter/
    thresholds.json
    run_metadata.json
    validation_metrics.json
    official_test_metrics.json
```

## Install

Use the same virtual environment in which the model was trained, or create one:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Your existing CUDA-enabled PyTorch installation can remain in place. Do not
replace it with a CPU-only build.

## Run

From the project root:

```powershell
streamlit run app.py
```

On first use, Hugging Face downloads:

1. `distilbert-base-uncased`, required beneath the local LoRA adapter;
2. `Salesforce/blip2-opt-2.7b` (~2.7B parameters), required for image captioning.

The trained adapter itself is already local in
`models/final_distilbert_lora/final_adapter`.

BLIP-2 is much larger than BLIP-1. A CUDA GPU with at least ~8 GB of free
memory is recommended; the app automatically loads it in float16 on GPU/MPS
and float32 on CPU. On CPU-only machines, expect a slow first caption while
the model loads and generates.

## CSV database

The application creates this automatically:

```text
data/toxicity_records.csv
```

Each row includes the submitted text or generated image caption, overall result,
detected labels, all six probabilities, all six thresholds, and the timestamp.

## Important model behavior

This is a six-label multi-label classifier. A single input may activate several
labels. The application uses the thresholds learned on the validation set:

- toxic: 0.85
- severe_toxic: 0.89
- obscene: 0.93
- threat: 0.83
- insult: 0.92
- identity_hate: 0.95

Do not replace these values with a universal 0.50 threshold.
=======
# Multimodal Toxic Content Classification

A Streamlit-based NLP application for detecting toxic content from both direct text input and uploaded images.

The system accepts:

1. Text entered directly by the user.
2. Images that are converted into text using an image-captioning model.

The resulting text is classified into multiple toxicity categories and automatically stored in a CSV database for later review and analysis.

---

## Project Status

This project is currently under development.

The planned implementation includes:

- Text toxicity classification.
- Image caption generation.
- Optional OCR extraction from images.
- Multi-label toxicity prediction.
- Automatic CSV database updates.
- A searchable prediction-history interface.
- Confidence scores and uncertainty handling.
- Model evaluation and threshold calibration.

---

## Project Objective

The purpose of this project is to build a multimodal toxic-content detection system that can process two types of input:

```text
Text input
    ↓
Toxicity classifier
    ↓
Classification result
    ↓
CSV database
>>>>>>> a86d9bb0fc23bcdab5e939a70bca65176ad3a0e3
