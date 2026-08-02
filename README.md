# ATS Resume Screening System

Production-ready ATS score prediction pipeline for resume and job-description matching.

## Features

- Loads the Hugging Face dataset `0xnbk/resume-ats-score-v1-en` directly through `datasets`
- Cleans resume and job text with deterministic preprocessing
- Generates BGE embeddings with `BAAI/bge-base-en-v1.5`
- Builds a 3072-dimensional feature vector from semantic pair interactions
- Trains an `XGBRegressor` for ATS score prediction
- Saves metrics, plots, model artifact, and cached embeddings
- Supports resume PDF or text inference

## Project Structure

- `preprocessing.py`: text cleaning and normalization
- `embedding.py`: BGE embedding generation and feature construction
- `train.py`: dataset loading, training, evaluation, plots, and artifact saving
- `inference.py`: CLI inference for PDF or text resumes
- `utils.py`: shared helpers, metrics, plots, and shortlisting

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py
```

The script will create:

- `models/ats_predictor.pkl`
- `embeddings/train_embeddings.npy`
- `embeddings/val_embeddings.npy`
- `outputs/metrics.json`
- `outputs/prediction_plot.png`
- `outputs/residual_distribution.png`
- `outputs/feature_importance.png`

## Inference

```bash
python inference.py --resume path\to\resume.pdf --job-description "Your job description here"
```

You can also pass plain resume text directly to `--resume`.

## Notes

- The pipeline automatically uses CUDA if available, otherwise CPU.
- Embeddings are cached and reused when the split size matches the cached file.
- The shortlist threshold is configurable with `--threshold`.
