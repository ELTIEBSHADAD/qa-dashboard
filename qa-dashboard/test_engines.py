import pandas as pd
import pytest
from stats_engine import calculate_statistics, calculate_agreement
from alert_engine import check_alerts
from benchmark_engine import benchmark_models

@pytest.fixture
def sample():
    return pd.DataFrame({
        "my_label": ["إيجابي", "سلبي", "محايد", "مختلط"],
        "my_label_2": ["إيجابي", "سلبي", "محايد", "مختلط"],
        "model_label": ["إيجابي", "سلبي", "إيجابي", "مختلط"],
        "llm_label": ["إيجابي", "سلبي", "محايد", "سلبي"],
    })

def test_statistics(sample):
    result = calculate_statistics(sample)
    assert result["sample_size"] == 4
    assert result["accuracy"] == 0.75
    assert 0 <= result["ci_low"] <= result["ci_high"] <= 1

def test_agreement(sample):
    result = calculate_agreement(sample)
    assert result["agreement"] == 1.0
    assert result["kappa"] == 1.0

def test_empty_statistics():
    df = pd.DataFrame(columns=["my_label", "my_label_2", "model_label"])
    assert calculate_statistics(df)["sample_size"] == 0

def test_alert_empty():
    assert check_alerts(pd.DataFrame())

def test_benchmark_uses_real_columns(sample):
    result, error = benchmark_models(sample, "model_label", "llm_label")
    assert error is None
    assert result["sample_size"] == 4
    assert result["model_a_acc"] == 0.75

def test_benchmark_missing_column(sample):
    result, error = benchmark_models(sample, "model_label", "missing")
    assert result is None
    assert error
