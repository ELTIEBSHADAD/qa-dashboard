# QA Dashboard patch

This patch replaces only these four files in your existing project:
- `app.py`
- `stats_engine.py`
- `benchmark_engine.py`
- `llm_classifier.py`

Keep your existing `annotations.csv`, `alert_engine.py`, `peer_review_engine.py`, and other project assets.

## Apply
1. Back up your current project folder.
2. Extract this ZIP.
3. Copy the four Python files into your existing `qa-dashboard` folder and overwrite the old versions.
4. Install dependencies: `pip install -r requirements.txt`
5. Run: `streamlit run app.py`

## Changes
- Date chart now groups by day using a true datetime axis.
- Error analysis always shows mismatches, even if `error_type` is absent.
- Model kappa uses valid paired rows only.
- Confusion matrix retains a stable set of Arabic sentiment classes plus any additional labels found.
- Model comparison exposes paired discordant counts alongside exact McNemar p-value.
- LLM prompts encode user text as JSON data; aspect extraction correctly handles fenced JSON and validates output.
- CSV upload caching uses file bytes to avoid stale file-object cache behavior.

## Important
The LLM functions return English sentiment labels (`positive`, `negative`, `neutral`, `mixed`), while the sample dashboard labels are Arabic. If you want to compare live LLM predictions directly with Arabic human labels, add an explicit, reviewed label mapping before inserting those predictions into the CSV.

The dashboard still imports `alert_engine.py` and `peer_review_engine.py` from your existing project. They are intentionally not replaced because they were not included in the files you uploaded.
