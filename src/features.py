"""Schema validation and behavioral feature engineering for gym churn modeling."""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Any

REQUIRED_FEATURE_COLUMNS: List[str] = [
    "gender",
    "Near_Location",
    "Partner",
    "Promo_friends",
    "Phone",
    "Contract_period",
    "Group_visits",
    "Age",
    "Avg_additional_charges_total",
    "Month_to_end_contract",
    "Lifetime",
    "Avg_class_frequency_total",
    "Avg_class_frequency_current_month",
]

TARGET_COLUMN = "Churn"

ENGINEERED_FEATURES: List[str] = [
    "freq_drop",
    "freq_ratio",
    "spend_per_month",
    "contract_remaining_ratio",
    "is_new_member",
]


def validate_columns(columns: Iterable[str], require_target: bool = True) -> None:
    """Ensure all expected columns are present before training or inference."""
    col_set = set(columns)
    expected = set(REQUIRED_FEATURE_COLUMNS)
    if require_target:
        expected.add(TARGET_COLUMN)
    missing = sorted(expected - col_set)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def compute_engineered_row(row: Mapping[str, Any]) -> Dict[str, float]:
    """Compute engineered behavioral features for a single member record.

    Pure-Python implementation so unit tests and lightweight inference work
    without requiring pandas.
    """
    freq_curr = float(row["Avg_class_frequency_current_month"])
    freq_total = float(row["Avg_class_frequency_total"])
    lifetime = max(float(row["Lifetime"]), 0.0)
    charges = float(row["Avg_additional_charges_total"])
    contract_period = max(float(row["Contract_period"]), 1.0)
    months_remaining = max(float(row["Month_to_end_contract"]), 0.0)

    return {
        # Negative values indicate a member is visiting less often than their historical norm
        "freq_drop": freq_curr - freq_total,
        # Smoothed ratio of recent vs. lifetime attendance frequency
        "freq_ratio": (freq_curr + 0.01) / (freq_total + 0.01),
        # Average monthly ancillary spend (normalized by tenure)
        "spend_per_month": charges / (lifetime + 1.0),
        # Fraction of contract still remaining (clamped to [0, 1])
        "contract_remaining_ratio": min(months_remaining / contract_period, 1.0),
        # Binary indicator for high-risk early-tenure members (<= 2 months)
        "is_new_member": 1.0 if lifetime <= 2.0 else 0.0,
    }


def add_engineered_features(df):
    """Return a copy of a pandas DataFrame with engineered behavioral features added."""
    validate_columns(df.columns, require_target=False)
    out = df.copy()

    lifetime = out["Lifetime"].clip(lower=0)
    contract_period = out["Contract_period"].clip(lower=1)
    months_remaining = out["Month_to_end_contract"].clip(lower=0)

    out["freq_drop"] = (
        out["Avg_class_frequency_current_month"] - out["Avg_class_frequency_total"]
    )
    out["freq_ratio"] = (
        out["Avg_class_frequency_current_month"] + 0.01
    ) / (out["Avg_class_frequency_total"] + 0.01)
    out["spend_per_month"] = out["Avg_additional_charges_total"] / (lifetime + 1.0)
    out["contract_remaining_ratio"] = (months_remaining / contract_period).clip(upper=1.0)
    out["is_new_member"] = (lifetime <= 2).astype(int)
    return out
