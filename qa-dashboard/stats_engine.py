"""Robust metrics for human/model annotation quality."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from statsmodels.stats.proportion import proportion_confint
from scipy.stats import chi2_contingency

REQUIRED_COLUMNS = {"my_label", "my_label_2", "model_label"}
# Stable order keeps all four sentiment classes visible, even when a class is absent.
LABELS = ["إيجابي", "سلبي", "محايد", "مختلط"]


def validate_dataframe(df: pd.DataFrame) -> list[str]:
    if not isinstance(df, pd.DataFrame):
        return ["Input must be a pandas DataFrame."]
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    errors = [f"Missing required column: {column}" for column in missing]
    if not errors and df.empty:
        errors.append("Dataset contains no rows.")
    return errors


def _valid_pair(df: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
    return df[[left, right]].dropna().copy()


def safe_kappa(left, right) -> float:
    """Return Cohen's kappa, using 0 when it is undefined for the sample."""
    if len(left) < 2 or pd.Series(left).nunique() < 2 or pd.Series(right).nunique() < 2:
        return 0.0
    value = cohen_kappa_score(left, right)
    return float(value) if pd.notna(value) else 0.0


def calculate_statistics(df: pd.DataFrame) -> dict:
    errors = validate_dataframe(df)
    # Empty filtered data is a valid state for this function; missing schema is not.
    missing = sorted(REQUIRED_COLUMNS - set(df.columns)) if isinstance(df, pd.DataFrame) else []
    if missing:
        raise ValueError("; ".join(f"Missing required column: {c}" for c in missing))
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    clean = _valid_pair(df, "my_label", "model_label")
    n = len(clean)
    if n == 0:
        return {
            "sample_size": 0, "accuracy": 0.0, "ci_low": 0.0, "ci_high": 0.0,
            "p_value": 1.0, "chi2": 0.0, "bias_data": pd.DataFrame(columns=["Human", "Model"]),
            "confusion": pd.DataFrame(0, index=LABELS, columns=LABELS),
            "warning": "No valid human/model label pairs are available.",
        }

    correct = clean["my_label"].eq(clean["model_label"])
    count_correct = int(correct.sum())
    low, high = proportion_confint(count_correct, n, method="wilson")

    observed = list(dict.fromkeys(LABELS + clean["my_label"].astype(str).tolist()
                                  + clean["model_label"].astype(str).tolist()))
    confusion = confusion_matrix(clean["my_label"], clean["model_label"], labels=observed)
    confusion_df = pd.DataFrame(confusion, index=observed, columns=observed)

    human_dist = clean["my_label"].value_counts(normalize=True)
    model_dist = clean["model_label"].value_counts(normalize=True)
    bias = pd.concat([human_dist.rename("Human"), model_dist.rename("Model")], axis=1).fillna(0)
    bias.index.name = "Label"

    contingency = pd.crosstab(clean["my_label"], clean["model_label"])
    p_value, chi2, warning = 1.0, 0.0, None
    if contingency.shape[0] >= 2 and contingency.shape[1] >= 2:
        try:
            chi2, p_value, _, expected = chi2_contingency(contingency)
            if (expected < 5).any():
                warning = (
                    "Some expected cell counts are below 5; interpret the chi-square "
                    "result cautiously. This test measures distribution association, "
                    "not model fairness or agreement."
                )
        except ValueError:
            warning = "Chi-square could not be calculated for this distribution."
    else:
        warning = "Chi-square requires at least two observed classes in both dimensions."

    return {
        "sample_size": n, "accuracy": float(correct.mean()),
        "ci_low": float(low), "ci_high": float(high),
        "p_value": float(p_value), "chi2": float(chi2),
        "bias_data": bias, "confusion": confusion_df, "warning": warning,
    }


def calculate_agreement(df: pd.DataFrame) -> dict:
    missing = sorted(REQUIRED_COLUMNS - set(df.columns)) if isinstance(df, pd.DataFrame) else []
    if missing:
        raise ValueError("; ".join(f"Missing required column: {c}" for c in missing))
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")
    pair = _valid_pair(df, "my_label", "my_label_2")
    if pair.empty:
        return {"sample_size": 0, "agreement": 0.0, "kappa": 0.0}
    return {
        "sample_size": len(pair),
        "agreement": float(pair["my_label"].eq(pair["my_label_2"]).mean()),
        "kappa": safe_kappa(pair["my_label"], pair["my_label_2"]),
    }
