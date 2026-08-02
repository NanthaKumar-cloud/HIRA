"""Text preprocessing utilities for resumes and job descriptions."""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass
class TextPreprocessor:
    """Perform deterministic text cleaning without stemming or lemmatization."""

    html_pattern: re.Pattern = re.compile(r"<[^>]+>")
    url_pattern: re.Pattern = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    email_pattern: re.Pattern = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", re.IGNORECASE)
    phone_pattern: re.Pattern = re.compile(
        r"(?:(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4})",
        re.IGNORECASE,
    )
    invisible_pattern: re.Pattern = re.compile(r"[\u0000-\u001F\u007F-\u009F\u200B-\u200F\uFEFF]")
    whitespace_pattern: re.Pattern = re.compile(r"\s+")

    def clean_text(self, text: str) -> str:
        """Clean a single text field while preserving technical tokens."""

        if text is None:
            return ""

        value = str(text)
        value = unicodedata.normalize("NFKC", value)
        value = html.unescape(value)
        value = self.html_pattern.sub(" ", value)
        value = self.url_pattern.sub(" ", value)
        value = self.email_pattern.sub(" ", value)
        value = self.phone_pattern.sub(" ", value)
        value = self.invisible_pattern.sub(" ", value)
        value = value.lower()
        value = self.whitespace_pattern.sub(" ", value).strip()
        return value

    def clean_series(self, series: pd.Series) -> pd.Series:
        """Clean a pandas series of text values."""

        return series.fillna("").astype(str).map(self.clean_text)

    def clean_dataframe(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Return a dataframe with cleaned resume and job description columns."""

        cleaned = dataframe.copy()
        cleaned["resume_text"] = self.clean_series(cleaned["resume_text"])
        cleaned["job_description"] = self.clean_series(cleaned["job_description"])
        return cleaned


def batch_clean_texts(texts: Iterable[str]) -> list[str]:
    """Convenience helper for batch text cleaning."""

    preprocessor = TextPreprocessor()
    return [preprocessor.clean_text(text) for text in texts]
