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
