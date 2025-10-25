# Traffic Volume Prediction — Streamlit interface

This repository includes a Streamlit UI to run a saved scikit-learn (or joblib) model stored as a `.pkl` file.

Files added:

- `app.py` — Streamlit app. Loads `traffic_volume_model.pkl` from the project root by default or you can upload a different `.pkl` via the sidebar. Accepts CSV uploads or a JSON object for a single row, runs `model.predict`, and returns results.
- `requirements.txt` — packages required to run the app.

How to run locally (PowerShell):

1. Create and activate a virtualenv (recommended):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the Streamlit app:

```powershell
streamlit run app.py
```

4. In the app sidebar you can upload a `.pkl` model (or place `traffic_volume_model.pkl` in the project root). Then upload a CSV with the model's feature columns or paste a JSON object for a single-row prediction.

Notes and tips:
- The model must expose a `predict` method. If you used preprocessing (scalers, encoders), save an sklearn Pipeline so the app doesn't need separate preprocessing steps.
- The CSV/JSON must contain the exact feature names and dtypes expected by the model.

If you want, I can:

- Add a short test script that loads the `.pkl` and runs predict on a synthetic row.
- Add an example CSV template with column names inferred from a saved model if it stores feature names.
