"""Semantic embedding generation for the ATS scoring model."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from preprocessing import TextPreprocessor
from utils import create_feature_matrix, ensure_dir, logger


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for embedding generation."""

    model_name: str = "BAAI/bge-base-en-v1.5"
    batch_size: int = 32
    max_length: int = 512


class BGEEmbeddingGenerator:
    """Generate BGE embeddings and construct ATS feature vectors."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig()
        self.preprocessor = TextPreprocessor()
        self.device = "cuda" if self._cuda_available() else "cpu"
        logger.info("Loading SentenceTransformer model on %s", self.device)
        self.model = SentenceTransformer(self.config.model_name, device=self.device)
        self.model.max_seq_length = self.config.max_length

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch

            return torch.cuda.is_available()
        except Exception:
            return False

    def encode_texts(self, texts: Sequence[str], batch_size: Optional[int] = None) -> np.ndarray:
        """Encode a list of texts into dense embeddings."""

        actual_batch_size = batch_size or self.config.batch_size
        cleaned_texts = [self.preprocessor.clean_text(text) for text in texts]
        vectors: list[np.ndarray] = []

        for start in tqdm(
            range(0, len(cleaned_texts), actual_batch_size),
            desc="Generating embeddings",
            unit="batch",
        ):
            batch = cleaned_texts[start : start + actual_batch_size]
            batch_embeddings = self.model.encode(
                batch,
                batch_size=actual_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
            vectors.append(np.asarray(batch_embeddings, dtype=np.float32))

        if not vectors:
            return np.empty((0, 768), dtype=np.float32)

        return np.vstack(vectors)

    def encode_pairs(self, resumes: Sequence[str], jobs: Sequence[str], batch_size: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode resume and job description pairs and build the final feature matrix."""

        resume_embeddings = self.encode_texts(resumes, batch_size=batch_size)
        job_embeddings = self.encode_texts(jobs, batch_size=batch_size)
        features = create_feature_matrix(resume_embeddings, job_embeddings)
        return resume_embeddings, job_embeddings, features

    def build_split_embeddings(
        self,
        dataframe: pd.DataFrame,
        cache_path: Path | str,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Create or load cached 3072-dimensional ATS features for one dataset split."""

        output_path = Path(cache_path)
        ensure_dir(output_path.parent)

        if output_path.exists():
            cached = np.load(output_path)
            if cached.shape[0] == len(dataframe) and cached.shape[1] == 3072:
                logger.info("Using cached embeddings from %s", output_path)
                return cached
            logger.info("Cached embeddings at %s do not match current data; regenerating.", output_path)

        _, _, features = self.encode_pairs(
            dataframe["resume_text"].astype(str).tolist(),
            dataframe["job_description"].astype(str).tolist(),
            batch_size=batch_size,
        )
        np.save(output_path, features)
        return features
