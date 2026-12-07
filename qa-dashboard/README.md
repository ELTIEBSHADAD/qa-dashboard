# AI QA Dashboard

A Streamlit dashboard for monitoring data-annotation quality and evaluating model predictions against a human reference.

## Features
- Human annotator agreement and Cohen's Kappa
- Model accuracy with a 95% Wilson confidence interval
- Confusion matrix, label distribution, and mismatch inspection
- Date and label filters, including CSV upload
- Statistical distribution comparison with interpretation caveats
- Optional Gemini-powered sentiment classification and aspect extraction
- Reproducible synthetic peer-review demonstration (clearly labelled as simulation)
- McNemar comparison using two **actual prediction columns**
- CSV and JSON export
- Unit tests for core analytics

## Data format
Required columns:
- `my_label`: human reference label
- `my_label_2`: second human annotation
- `model_label`: model prediction

Optional columns: `id`, `text`, `date`, `error_type`, `llm_label`, and additional model prediction columns.

Labels should be consistent across rows. The included sample uses Arabic sentiment labels: `إيجابي`, `سلبي`, `محايد`, `مختلط`.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Run tests
```bash
pytest -q
```

## Gemini API
The API key is entered at runtime and is not written to a file. For production, use Streamlit secrets or a managed secret store instead of sharing keys in screenshots or logs.

## Important interpretation notes
- `my_label` is treated as the reference label for model accuracy; it is not necessarily objective ground truth.
- Cohen's Kappa can be unstable for very small or highly imbalanced samples.
- The chi-square test here evaluates association between human and model label distributions; it does **not** establish fairness or prove bias by itself.
- Peer-review results are simulated and must not be presented as real annotator performance.
- McNemar's test compares paired correctness of two supplied prediction columns. It does not generate model predictions.
