"""Shared utilities for the ATS resume screening project."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import DatasetDict, load_dataset
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

LOGGER_NAME = "ats_screening"
DEFAULT_DATASET_NAME = "0xnbk/resume-ats-score-v1-en"
DEFAULT_RANDOM_STATE = 42


@dataclass(frozen=True)
class DatasetColumns:
    """Resolved column mapping for a dataset split."""

    resume_column: Optional[str]
    job_column: Optional[str]
    score_column: Optional[str]
    combined_text_column: Optional[str]


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the project logger."""

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )
        logger.addHandler(handler)
    return logger


logger = setup_logging()


def ensure_dir(path: Path | str) -> Path:
    """Create a directory if it does not already exist."""

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def to_serializable(value: Any) -> Any:
    """Convert numpy types and arrays to JSON-serializable Python objects."""

    if isinstance(value, dict):
        return {str(key): to_serializable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def save_json(data: Dict[str, Any], path: Path | str) -> None:
    """Write a dictionary to disk as formatted JSON."""

    output_path = Path(path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(to_serializable(data), handle, indent=4, ensure_ascii=False)


def detect_columns(df: pd.DataFrame) -> DatasetColumns:
    """Detect resume, job description and ATS score columns from a dataframe."""

    normalized = {column.lower().strip(): column for column in df.columns}

    resume_candidates = [
        "resume",
        "resume_text",
        "cv",
        "candidate_resume",
        "candidate_cv",
        "resume_content",
        "text_resume",
    ]
    job_candidates = [
        "job_description",
        "job description",
        "job_desc",
        "jd",
        "description",
        "job_text",
        "job_posting",
        "role_description",
    ]
    score_candidates = [
        "ats_score",
        "score",
        "target",
        "label",
        "compatibility_score",
        "rating",
    ]
    combined_candidates = [
        "text",
        "combined_text",
        "content",
        "input",
        "pair",
        "resume_job_text",
        "resume_and_job",
        "resume_job",
    ]

    def first_match(candidates: Iterable[str]) -> Optional[str]:
        for candidate in candidates:
            if candidate in normalized:
                return normalized[candidate]
        return None

    resume_column = first_match(resume_candidates)
    job_column = first_match(job_candidates)
    score_column = first_match(score_candidates)
    combined_column = first_match(combined_candidates)

    if resume_column is None and combined_column is not None:
        return DatasetColumns(None, None, score_column, combined_column)

    if job_column is None and combined_column is not None:
        return DatasetColumns(None, None, score_column, combined_column)

    return DatasetColumns(resume_column, job_column, score_column, combined_column)


def split_combined_text(text: str) -> Tuple[str, str]:
    """Split a combined resume/job string into separate texts."""

    if not isinstance(text, str):
        return "", ""

    patterns = [
        r"\s*\[sep\]\s*",
        r"\s*<sep>\s*",
        r"\s*\|\|\|\s*",
        r"\s*\|\|\s*",
        r"\s*\n\s*\n\s*",
    ]

    for pattern in patterns:
        parts = re.split(pattern, text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            resume_part, job_part = parts[0].strip(), parts[1].strip()
            if resume_part or job_part:
                return resume_part, job_part

    return text.strip(), ""


def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe with resume_text, job_description and ats_score columns."""

    columns = detect_columns(df)
    frame = df.copy()

    if columns.combined_text_column and (
        columns.resume_column is None or columns.job_column is None
    ):
        resume_values = []
        job_values = []
        for text in frame[columns.combined_text_column].fillna("").astype(str):
            resume_text, job_text = split_combined_text(text)
            resume_values.append(resume_text)
            job_values.append(job_text)
        frame["resume_text"] = resume_values
        frame["job_description"] = job_values
    else:
        if columns.resume_column is None or columns.job_column is None:
            raise ValueError(
                "Unable to identify separate resume and job description columns."
            )
        frame["resume_text"] = frame[columns.resume_column].fillna("").astype(str)
        frame["job_description"] = frame[columns.job_column].fillna("").astype(str)

    if columns.score_column is None:
        raise ValueError("Unable to identify ATS score column.")

    frame["ats_score"] = pd.to_numeric(frame[columns.score_column], errors="coerce")
    frame = frame.dropna(subset=["ats_score"])
    frame["ats_score"] = frame["ats_score"].clip(0, 100).astype(float)
    frame["resume_text"] = frame["resume_text"].fillna("").astype(str)
    frame["job_description"] = frame["job_description"].fillna("").astype(str)
    return frame[["resume_text", "job_description", "ats_score"]].reset_index(drop=True)


def load_hf_dataset(
    dataset_name: str = DEFAULT_DATASET_NAME,
    max_samples: int | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the Hugging Face dataset and return standardized train/validation dataframes."""

    dataset: DatasetDict = load_dataset(dataset_name)

    train_split_name = "train" if "train" in dataset else list(dataset.keys())[0]
    validation_split_name = (
        "validation"
        if "validation" in dataset
        else ("val" if "val" in dataset else None)
    )

    train_df = standardize_dataframe(dataset[train_split_name].to_pandas())
    if validation_split_name is None:
        from sklearn.model_selection import train_test_split

        train_frame, validation_frame = train_test_split(
            train_df,
            test_size=0.2,
            random_state=DEFAULT_RANDOM_STATE,
        )
        train_df = train_frame.reset_index(drop=True)
        validation_df = validation_frame.reset_index(drop=True)
    else:
        validation_df = standardize_dataframe(dataset[validation_split_name].to_pandas())

    if max_samples is not None and max_samples > 0:
        train_size = min(len(train_df), max_samples)
        validation_size = min(len(validation_df), max(1, max_samples // 2))
        train_df = train_df.sample(n=train_size, random_state=DEFAULT_RANDOM_STATE).reset_index(drop=True)
        validation_df = (
            validation_df.sample(n=validation_size, random_state=DEFAULT_RANDOM_STATE)
            .reset_index(drop=True)
        )

    return train_df, validation_df


def create_feature_matrix(
    resume_embeddings: np.ndarray,
    job_embeddings: np.ndarray,
) -> np.ndarray:
    """Construct the 3072-dimensional feature matrix from two embedding matrices."""

    if resume_embeddings.shape != job_embeddings.shape:
        raise ValueError("Resume and job description embeddings must have the same shape.")

    absolute_difference = np.abs(resume_embeddings - job_embeddings)
    elementwise_product = resume_embeddings * job_embeddings
    return np.concatenate(
        [resume_embeddings, job_embeddings, absolute_difference, elementwise_product],
        axis=1,
    )


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute the required regression, correlation and error statistics."""

    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    residuals = y_true - y_pred

    metrics: Dict[str, float] = {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "Explained Variance Score": float(explained_variance_score(y_true, y_pred)),
        "Median Absolute Error": float(median_absolute_error(y_true, y_pred)),
        "Residual Mean": float(np.mean(residuals)),
        "Residual Std": float(np.std(residuals, ddof=1) if residuals.size > 1 else 0.0),
        "Maximum Error": float(np.max(np.abs(residuals))) if residuals.size else 0.0,
        "Minimum Error": float(np.min(np.abs(residuals))) if residuals.size else 0.0,
    }

    non_zero_mask = np.abs(y_true) > 1e-8
    if np.any(non_zero_mask):
        metrics["MAPE"] = float(
            np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask]))
            * 100.0
        )
    else:
        metrics["MAPE"] = 0.0

    if len(y_true) > 1 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        metrics["Pearson"] = float(pearsonr(y_true, y_pred)[0])
        metrics["Spearman"] = float(spearmanr(y_true, y_pred)[0])
    else:
        metrics["Pearson"] = 0.0
        metrics["Spearman"] = 0.0

    return metrics


def plot_prediction_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path | str,
) -> None:
    """Save an actual vs predicted scatter plot."""

    output = Path(output_path)
    ensure_dir(output.parent)
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.7, edgecolors="none")
    min_value = float(min(np.min(y_true), np.min(y_pred)))
    max_value = float(max(np.max(y_true), np.max(y_pred)))
    plt.plot([min_value, max_value], [min_value, max_value], linestyle="--", color="red")
    plt.xlabel("Actual ATS Score")
    plt.ylabel("Predicted ATS Score")
    plt.title("Actual vs Predicted ATS Score")
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()


def plot_residual_distribution(residuals: np.ndarray, output_path: Path | str) -> None:
    """Save a residual distribution plot."""

    output = Path(output_path)
    ensure_dir(output.parent)
    plt.figure(figsize=(8, 6))
    plt.hist(residuals, bins=30, alpha=0.8, color="#1f77b4", edgecolor="white")
    plt.axvline(0.0, color="red", linestyle="--")
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution")
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()


def plot_feature_importance(model: Any, output_path: Path | str, top_n: int = 30) -> None:
    """Save a feature importance plot for the trained model."""

    output = Path(output_path)
    ensure_dir(output.parent)

    if not hasattr(model, "feature_importances_"):
        raise AttributeError("The supplied model does not expose feature_importances_.")

    importances = np.asarray(model.feature_importances_, dtype=float)
    indices = np.argsort(importances)[::-1][:top_n]
    top_importances = importances[indices][::-1]
    labels = [f"f{index}" for index in indices][::-1]

    plt.figure(figsize=(10, max(6, int(top_n * 0.25))))
    plt.barh(labels, top_importances, color="#2ca02c")
    plt.xlabel("Importance")
    plt.title("Top Feature Importances")
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()


def shortlist(score: float, threshold: float = 75.0) -> str:
    """Shortlist a candidate based on the predicted ATS score."""

    return "Selected" if float(score) >= float(threshold) else "Rejected"
