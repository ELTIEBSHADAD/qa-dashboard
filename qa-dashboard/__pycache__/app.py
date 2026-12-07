"""Streamlit dashboard for annotation quality monitoring."""
from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from stats_engine import calculate_statistics, calculate_agreement, validate_dataframe, safe_kappa
from alert_engine import check_alerts
from llm_classifier import classify_with_llm, extract_aspects_with_llm
from peer_review_engine import simulate_and_evaluate_peers
from benchmark_engine import benchmark_models

st.set_page_config(page_title="AI QA Dashboard", page_icon="📊", layout="wide")
st.title("📊 AI QA Dashboard")
st.caption("Annotation quality monitoring • Human agreement • Model evaluation")


@st.cache_data(show_spinner=False)
def load_data(file_bytes):
    if file_bytes is not None:
        import io
        return pd.read_csv(io.BytesIO(file_bytes))
    return pd.read_csv(Path(__file__).with_name("annotations.csv"))


uploaded = st.sidebar.file_uploader("Upload annotation CSV", type=["csv"])
try:
    source_df = load_data(uploaded.getvalue() if uploaded else None)
except Exception as exc:
    st.error(f"Could not read CSV: {exc}")
    st.stop()

errors = validate_dataframe(source_df)
if errors:
    st.error("Invalid dataset: " + " | ".join(errors))
    st.info("Required columns: my_label, my_label_2, model_label")
    st.stop()

if "date" in source_df.columns:
    # Parse mixed date formats/time zones consistently, then use timezone-naive UTC.
    parsed_dates = pd.to_datetime(source_df["date"], errors="coerce", utc=True)
    source_df["date"] = parsed_dates.dt.tz_convert(None)

st.sidebar.header("Filters")
filtered = source_df.copy()
labels = sorted(filtered["my_label"].dropna().astype(str).unique().tolist())
chosen = st.sidebar.multiselect("Human labels", labels, default=labels)
filtered = filtered[filtered["my_label"].astype(str).isin(chosen)]

if "date" in filtered.columns and filtered["date"].notna().any():
    dates = filtered["date"].dropna()
    selected_range = st.sidebar.date_input(
        "Date range", value=(dates.min().date(), dates.max().date()),
        min_value=dates.min().date(), max_value=dates.max().date()
    )
    if isinstance(selected_range, (tuple, list)) and len(selected_range) == 2:
        start_date, end_date = selected_range
        filtered = filtered[filtered["date"].dt.date.between(start_date, end_date)]

if filtered.empty:
    st.warning("No records match the selected filters. Change the filters to continue.")
    st.stop()

alerts = check_alerts(filtered)
for alert in alerts:
    (st.error if alert.get("level") == "error" else st.warning)(alert.get("message", "Quality alert"))

agreement = calculate_agreement(filtered)
stats = calculate_statistics(filtered)
model_pairs = filtered[["my_label", "model_label"]].dropna()
model_kappa = safe_kappa(model_pairs["my_label"], model_pairs["model_label"]) if not model_pairs.empty else 0.0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Human agreement", f'{agreement["agreement"]:.1%}', help="Exact match between the two human annotation columns.")
c2.metric("Model accuracy", f'{stats["accuracy"]:.1%}', help="Model label compared with my_label as reference.")
c3.metric("Human Cohen's κ", f'{agreement["kappa"]:.2f}')
c4.metric("Model Cohen's κ", f'{model_kappa:.2f}')
st.caption(f'Model comparison sample: {stats["sample_size"]} records • Human agreement sample: {agreement["sample_size"]}')

left, right = st.columns(2)
with left:
    st.subheader("Human label distribution")
    counts = filtered["my_label"].value_counts().rename_axis("Label").reset_index(name="Count")
    if not counts.empty:
        st.plotly_chart(px.pie(counts, names="Label", values="Count", hole=.35), use_container_width=True)
with right:
    st.subheader("Human vs model distribution")
    if not stats["bias_data"].empty:
        bias_plot = stats["bias_data"].reset_index()
        st.plotly_chart(px.bar(bias_plot, x="Label", y=["Human", "Model"], barmode="group"), use_container_width=True)

st.subheader("Confusion matrix")
# Keep row/column categories aligned. The stats engine supplies its known labels;
# reindexing also protects the chart if a class is absent from the filtered sample.
confusion_df = stats["confusion"].copy()
matrix_labels = list(dict.fromkeys(list(confusion_df.index) + list(confusion_df.columns)))
confusion_df = confusion_df.reindex(
    index=matrix_labels, columns=matrix_labels, fill_value=0
)
import plotly.graph_objects as go
matrix_fig = go.Figure(data=go.Heatmap(
    z=confusion_df.to_numpy(),
    x=[str(label) for label in confusion_df.columns],
    y=[str(label) for label in confusion_df.index],
    colorscale="Blues",
    text=confusion_df.to_numpy(),
    texttemplate="%{text}",
    hovertemplate="Human: %{y}<br>Model: %{x}<br>Count: %{z}<extra></extra>",
    colorbar={"title": "Count"},
))
matrix_fig.update_layout(
    xaxis_title="Model prediction",
    yaxis_title="Human reference",
    yaxis={"autorange": "reversed"},
    height=480,
    margin={"l": 30, "r": 20, "t": 20, "b": 70},
)
st.plotly_chart(matrix_fig, use_container_width=True)
if stats.get("warning"):
    st.info(stats["warning"])

st.subheader("Error analysis")
errors_df = filtered[
    filtered["my_label"].notna() & filtered["model_label"].notna()
    & filtered["my_label"].ne(filtered["model_label"])
]
st.metric("Mismatches", len(errors_df))
show_cols = [c for c in ["id", "date", "text", "my_label", "model_label", "error_type"] if c in errors_df.columns]
if show_cols:
    st.dataframe(errors_df[show_cols], use_container_width=True)
else:
    st.dataframe(errors_df, use_container_width=True)

if "date" in filtered.columns:
    temporal_base = filtered.dropna(subset=["date", "my_label", "model_label"]).copy()
    if not temporal_base.empty:
        st.subheader("Model accuracy over time")
        # Normalize to calendar days before aggregation; this avoids time-of-day
        # values (including 23:59:59.999) appearing as separate x-axis ticks.
        temporal_base["Date"] = temporal_base["date"].dt.normalize()
        temporal_base["correct"] = temporal_base["my_label"].eq(
            temporal_base["model_label"]
        )
        temporal = (
            temporal_base.groupby("Date", as_index=False)
            .agg(accuracy=("correct", "mean"), sample_size=("correct", "size"))
            .sort_values("Date")
        )
        chart = px.line(
            temporal, x="Date", y="accuracy", markers=True,
            hover_data={"sample_size": True, "accuracy": ":.1%"},
        )
        chart.update_yaxes(tickformat=".0%", range=[0, 1], title="Accuracy")
        chart.update_xaxes(
            type="date", tickformat="%Y-%m-%d", title="Date",
            rangeslider_visible=True,
        )
        st.plotly_chart(chart, use_container_width=True)

st.subheader("Statistical quality report")
a, b = st.columns(2)
a.metric("95% Wilson CI — lower", f'{stats["ci_low"]:.1%}')
b.metric("95% Wilson CI — upper", f'{stats["ci_high"]:.1%}')
st.caption(
    f'Chi-square p-value: {stats["p_value"]:.4f}. '
    "This tests association between label distributions; it is not a direct measure of agreement or fairness."
)

st.divider()
st.header("🤖 Live LLM evaluation")
st.warning("Live API calls are separate from CSV metrics. Do not enter a production secret on a shared machine.")
api_key = st.text_input("Gemini API key", type="password")
text_input = st.text_area("Text to classify")
if st.button("Classify text", disabled=not (api_key and text_input.strip())):
    with st.spinner("Evaluating text..."):
        st.write("Result:", classify_with_llm(text_input, api_key))

aspect_text = st.text_area("Text for aspect-based sentiment analysis")
if st.button("Extract aspects", disabled=not (api_key and aspect_text.strip())):
    with st.spinner("Extracting aspects..."):
        result = extract_aspects_with_llm(aspect_text, api_key)
    if result and "error" in result[0]:
        st.error(result[0]["error"])
    else:
        st.dataframe(pd.DataFrame(result), use_container_width=True)

st.divider()
st.header("👥 Peer review simulation")
st.caption("Synthetic annotators only — these are not real peer-review results.")
if st.button("Run reproducible peer simulation"):
    try:
        sim, fleiss, reliability, _ = simulate_and_evaluate_peers(filtered)
        st.metric("Fleiss' κ (simulated)", f"{fleiss:.2f}")
        st.dataframe(pd.DataFrame(reliability.items(), columns=["Annotator", "Agreement with reference"]), use_container_width=True)
        st.dataframe(sim, use_container_width=True)
    except (ValueError, KeyError) as exc:
        st.warning(str(exc))

st.divider()
st.header("⚖️ Model comparison")
st.caption("Compares existing prediction columns against the human reference; no synthetic predictions are generated.")
prediction_cols = [c for c in ["model_label", "llm_label", "model_b_label"] if c in filtered.columns]
if len(prediction_cols) >= 2:
    model_a = st.selectbox("Model A", prediction_cols, index=0)
    model_b = st.selectbox("Model B", prediction_cols, index=1)
    if model_a != model_b and st.button("Compare models"):
        result, error = benchmark_models(filtered, model_a, model_b)
        if error:
            st.warning(error)
        else:
            x, y, z = st.columns(3)
            x.metric(model_a, f'{result["model_a_acc"]:.1%}')
            y.metric(model_b, f'{result["model_b_acc"]:.1%}')
            z.metric("McNemar p-value", f'{result["p_value"]:.4f}')
            st.caption(f'Paired comparison sample: {result["sample_size"]} • A-only correct: {result["a_only_correct"]} • B-only correct: {result["b_only_correct"]}')
else:
    st.info("Add at least two prediction columns (for example model_label and llm_label) to compare models.")

st.divider()
st.header("⬇️ Export")
st.download_button("Download filtered CSV", filtered.to_csv(index=False).encode("utf-8-sig"),
                   "qa_filtered_data.csv", "text/csv")
report = {
    "sample_size": stats["sample_size"], "accuracy": stats["accuracy"],
    "confidence_interval_95": [stats["ci_low"], stats["ci_high"]],
    "human_agreement_sample_size": agreement["sample_size"],
    "human_agreement": agreement["agreement"], "human_kappa": agreement["kappa"],
    "model_kappa": float(model_kappa), "chi_square_p_value": stats["p_value"],
}
st.download_button("Download metrics JSON", json.dumps(report, ensure_ascii=False, indent=2),
                   "qa_metrics.json", "application/json")
with st.expander("View filtered source data"):
    st.dataframe(filtered, use_container_width=True)
