"""Peer-review simulation. Clearly labelled as synthetic data."""
import random
import pandas as pd
import numpy as np
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters

def simulate_and_evaluate_peers(df, sample_size=10, seed=42):
    if df is None or df.empty or "my_label" not in df.columns:
        raise ValueError("A non-empty dataframe with my_label is required.")
    rng = random.Random(seed)
    labels = sorted(df["my_label"].dropna().unique().tolist())
    if len(labels) < 2:
        raise ValueError("At least two label classes are required for peer simulation.")
    simulated = []
    for _, row in df.dropna(subset=["my_label"]).head(sample_size).iterrows():
        truth = row["my_label"]
        record = {"item_id": row.get("id", len(simulated)), "true_label": truth,
                  "Annotator_1 (You)": truth}
        for index, reliability in enumerate((0.95, 0.85, 0.70, 0.50), start=2):
            record[f"Annotator_{index}"] = truth if rng.random() < reliability else rng.choice(labels)
        simulated.append(record)
    result = pd.DataFrame(simulated)
    cols = ["Annotator_1 (You)", "Annotator_2", "Annotator_3", "Annotator_4", "Annotator_5"]
    matrix, _ = aggregate_raters(result[cols].values)
    kappa = float(fleiss_kappa(matrix, method="fleiss"))
    reliability = {c: float(result[c].eq(result["true_label"]).mean()) for c in cols}
    return result, kappa, reliability, labels
