"""Compare two existing prediction columns against one human reference."""
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar


def benchmark_models(df, model_a_col="model_label", model_b_col="llm_label", truth_col="my_label"):
    required = {truth_col, model_a_col, model_b_col}
    if not isinstance(df, pd.DataFrame):
        return None, "يجب إدخال جدول بيانات صالح."
    missing = required - set(df.columns)
    if missing:
        return None, "الأعمدة المطلوبة غير موجودة: " + ", ".join(sorted(missing))
    if model_a_col == model_b_col:
        return None, "اختر عمودين مختلفين للنموذجين."

    clean = df[[truth_col, model_a_col, model_b_col]].dropna()
    if len(clean) < 2:
        return None, "نحتاج إلى عينتين صالحتين على الأقل للمقارنة."

    a_correct = clean[model_a_col].eq(clean[truth_col])
    b_correct = clean[model_b_col].eq(clean[truth_col])
    both = int((a_correct & b_correct).sum())
    a_only = int((a_correct & ~b_correct).sum())
    b_only = int((~a_correct & b_correct).sum())
    neither = int((~a_correct & ~b_correct).sum())

    # McNemar's test uses the discordant pairs (a_only and b_only).
    table = [[both, a_only], [b_only, neither]]
    test = mcnemar(table, exact=True)
    return {
        "sample_size": len(clean),
        "model_a_acc": float(a_correct.mean()),
        "model_b_acc": float(b_correct.mean()),
        "model_a_correct": int(a_correct.sum()),
        "model_b_correct": int(b_correct.sum()),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_correct": both,
        "both_wrong": neither,
        "p_value": float(test.pvalue),
        "table": table,
        "model_a_name": model_a_col,
        "model_b_name": model_b_col,
    }, None
