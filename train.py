"""Train the ATS resume screening model end to end."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from xgboost import XGBRegressor
from tqdm import tqdm

from embedding import BGEEmbeddingGenerator, EmbeddingConfig
from preprocessing import TextPreprocessor
from utils import (
    DEFAULT_RANDOM_STATE,
    compute_regression_metrics,
    ensure_dir,
    load_hf_dataset,
    logger,
    plot_feature_importance,
    plot_prediction_scatter,
    plot_residual_distribution,
    save_json,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODEL_PATH = MODELS_DIR / "ats_predictor.pkl"
TRAIN_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "train_embeddings.npy"
VAL_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "val_embeddings.npy"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
PREDICTION_PLOT_PATH = OUTPUTS_DIR / "prediction_plot.png"
RESIDUAL_PLOT_PATH = OUTPUTS_DIR / "residual_distribution.png"
FEATURE_IMPORTANCE_PATH = OUTPUTS_DIR / "feature_importance.png"


def build_model() -> XGBRegressor:
    """Create the configured XGBoost regressor."""

    return XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=DEFAULT_RANDOM_STATE,
        n_jobs=-1,
    )


def train_and_evaluate(max_samples: int | None = None) -> Dict[str, float]:
    """Execute the full training and evaluation workflow."""

    ensure_dir(DATA_DIR)
    ensure_dir(MODELS_DIR)
    ensure_dir(EMBEDDINGS_DIR)
    ensure_dir(OUTPUTS_DIR)

    logger.info("Loading Hugging Face dataset")
    train_df, val_df = load_hf_dataset(max_samples=max_samples)
    if max_samples is not None:
        logger.info("Training with %d train rows and %d validation rows", len(train_df), len(val_df))
    logger.info("Dataset loaded successfully")

    logger.info("Starting text preprocessing")
    preprocessor = TextPreprocessor()
    train_df = preprocessor.clean_dataframe(train_df)
    val_df = preprocessor.clean_dataframe(val_df)
    logger.info("Resume parsing completed")

    embedding_generator = BGEEmbeddingGenerator(EmbeddingConfig(batch_size=16))
    logger.info("Generating or loading cached train embeddings")
    train_features = embedding_generator.build_split_embeddings(train_df, TRAIN_EMBEDDINGS_PATH)
    logger.info("Generating or loading cached validation embeddings")
    val_features = embedding_generator.build_split_embeddings(val_df, VAL_EMBEDDINGS_PATH)
    logger.info("Embeddings generated successfully")

    y_train = train_df["ats_score"].to_numpy(dtype=float)
    y_val = val_df["ats_score"].to_numpy(dtype=float)

    model = build_model()
    logger.info("Training model")
    model.fit(
        train_features,
        y_train,
        eval_set=[(val_features, y_val)],
        verbose=False,
    )
    logger.info("Model trained successfully")

    val_predictions = model.predict(val_features)
    metrics = compute_regression_metrics(y_val, val_predictions)

    cv = KFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    rmse_scores = -cross_val_score(
        build_model(),
        train_features,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    metrics["Average RMSE (5-Fold CV)"] = float(np.mean(rmse_scores))
    metrics["RMSE Std (5-Fold CV)"] = float(np.std(rmse_scores, ddof=1) if len(rmse_scores) > 1 else 0.0)

    plot_prediction_scatter(y_val, val_predictions, PREDICTION_PLOT_PATH)
    plot_residual_distribution(y_val - val_predictions, RESIDUAL_PLOT_PATH)
    plot_feature_importance(model, FEATURE_IMPORTANCE_PATH)
    logger.info("Plots saved successfully")

    save_json(metrics, METRICS_PATH)
    logger.info("Metrics saved successfully")

    joblib.dump(model, MODEL_PATH)
    logger.info("Model saved to %s", MODEL_PATH)

    return metrics


def build_argument_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for the training workflow."""

    parser = argparse.ArgumentParser(description="Train the ATS resume scoring model")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap for train/validation rows to keep local runs fast.",
    )
    return parser


def main() -> None:
    """Train the model and print the completion banner."""

    parser = build_argument_parser()
    args = parser.parse_args()
    metrics = train_and_evaluate(max_samples=args.max_samples)
    print("================================================")
    print("ATS MODEL TRAINING COMPLETED")
    print("================================================")
    print("Dataset Loaded Successfully")
    print("Resume Parsing Completed")
    print("Embeddings Generated Successfully")
    print("Model Trained Successfully")
    print("Model Saved:")
    print("models/ats_predictor.pkl")
    print("Embeddings Saved:")
    print("embeddings/train_embeddings.npy")
    print("embeddings/val_embeddings.npy")
    print("Metrics Saved:")
    print("outputs/metrics.json")
    print("Plots Saved:")
    print("outputs/prediction_plot.png")
    print("outputs/residual_distribution.png")
    print("outputs/feature_importance.png")
    print("Ready for Inference.")
    logger.info("Final metrics: %s", metrics)


if __name__ == "__main__":
    main()
