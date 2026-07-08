from __future__ import annotations

import pandas as pd
from pandas.errors import EmptyDataError
from typing import Iterable

from src.utils.config import CONFIG, resolve_path
from src.utils.logger import get_logger

logger = get_logger("customer-segmentation")


class DataLoadingError(Exception):
    """User-facing safe exception for dataset loading failures."""


def _normalize_gender_series(s: pd.Series) -> pd.Series:
    # Safe normalization for analytics; keep original casing elsewhere if desired.
    # We won't modify clustering inputs based on gender.
    s = s.astype(str)
    return s.str.strip().str.title()


def validate_required_columns(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise DataLoadingError(f"Dataset is missing required columns: {', '.join(missing)}")


@staticmethod
def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_mall_customers(csv_path: str | None = None) -> pd.DataFrame:
    """
    Load Mall_Customers.csv using pathlib, validate, and return a clean DataFrame.

    Streamlit UI should catch DataLoadingError and display the message without stack traces.
    """
    path = resolve_path(CONFIG.data_relpath) if csv_path is None else resolve_path(csv_path)

    if not path.exists():
        raise DataLoadingError(
            f"Could not find dataset at: {path}. "
            f"Please place Mall_Customers.csv at data/Mall_Customers.csv."
        )

    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        raise DataLoadingError(f"Dataset file not found: {path}")
    except EmptyDataError:
        raise DataLoadingError("Dataset appears to be empty. Please provide a valid CSV file.")
    except Exception as e:
        logger.exception("CSV loading failed")
        raise DataLoadingError("Failed to load the dataset due to a CSV parsing error.") from e

    if df is None or df.empty:
        raise DataLoadingError("Dataset is empty after loading. Please provide valid customer records.")

    validate_required_columns(df, CONFIG.required_columns)

    # Basic cleanup: normalize gender values for analytics.
    if "Gender" in df.columns:
        df["Gender"] = _normalize_gender_series(df["Gender"])

    return df
