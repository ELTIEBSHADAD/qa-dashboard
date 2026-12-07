"""Rule-based alerts with safe handling of empty/invalid datasets."""
from stats_engine import calculate_statistics, calculate_agreement

def check_alerts(df, kappa_threshold=0.80, agreement_threshold=0.90, accuracy_threshold=0.85):
    if df is None or df.empty:
        return [{"level": "warning", "message": "لا توجد بيانات كافية لإصدار تنبيهات."}]
    alerts = []
    try:
        agreement = calculate_agreement(df)
        stats = calculate_statistics(df)
    except (ValueError, KeyError) as exc:
        return [{"level": "error", "message": f"تعذر تحليل البيانات: {exc}"}]
    if agreement["sample_size"] < 2 or stats["sample_size"] < 2:
        alerts.append({"level": "warning", "message": "العينة صغيرة؛ تعامل مع المؤشرات بحذر."})
    if agreement["kappa"] < kappa_threshold:
        alerts.append({"level": "error", "message": f"Cohen's Kappa منخفض ({agreement['kappa']:.2f}). راجع إرشادات التصنيف."})
    if agreement["agreement"] < agreement_threshold:
        alerts.append({"level": "warning", "message": f"الاتساق أقل من {agreement_threshold:.0%} ({agreement['agreement']:.1%})."})
    if stats["accuracy"] < accuracy_threshold:
        alerts.append({"level": "warning", "message": f"دقة النموذج أقل من {accuracy_threshold:.0%} ({stats['accuracy']:.1%})."})
    return alerts
