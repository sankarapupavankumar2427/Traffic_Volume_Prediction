import streamlit as st
import pandas as pd
import os
import io
import json
import pickle
from typing import Optional

st.set_page_config(page_title="Traffic Volume Prediction", layout="wide")

st.title("Traffic Volume Prediction")

st.markdown(
    "Upload or select a model (.pkl). Then provide input data as a CSV file (multiple rows) or as a JSON object for a single row. The app will run the model's `predict` method and show results.`"
)

def load_model_from_path(path: str):
    # Try joblib first (if pickled with joblib), fall back to pickle
    try:
        import joblib

        return joblib.load(path)
    except Exception as e_job:
        # fall through to try pickle; but capture exception
        job_exc = e_job
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        msg = str(e)
        # Common causes: sklearn version mismatch leading to missing private classes
        if "RemainderColsList" in msg or "STACK_GLOBAL requires str" in msg or "_RemainderColsList" in msg:
            raise RuntimeError(
                "Failed to load model due to sklearn version incompatibility. "
                "The model was likely saved with an older scikit-learn (e.g. 1.6.1). "
                "Please install scikit-learn==1.6.1 (or re-save the model with your current scikit-learn). "
                f"Original error: {e}"
            )
        # otherwise show both joblib/pickle errors
        raise RuntimeError(f"Failed to load model from {path}: joblib error={job_exc!r}, pickle error={e}")


def load_model_uploaded(uploaded_file: io.BytesIO):
    # save to a temporary buffer and try to load
    data = uploaded_file.read()
    try:
        import joblib

        return joblib.load(io.BytesIO(data))
    except Exception as e_job:
        job_exc = e_job
    try:
        return pickle.loads(data)
    except Exception as e:
        msg = str(e)
        if "RemainderColsList" in msg or "STACK_GLOBAL requires str" in msg:
            raise RuntimeError(
                "Failed to load uploaded model due to sklearn version incompatibility. "
                "Install scikit-learn==1.6.1 or re-save the model with your current scikit-learn. "
                f"Original error: {e}"
            )
        raise RuntimeError(f"Failed to load uploaded model: joblib error={job_exc!r}, pickle error={e}")


st.sidebar.header("Model")
uploaded_model = st.sidebar.file_uploader("Upload model (.pkl)", type=["pkl"], help="If not provided, the app will try to use ./traffic_volume_model.pkl")

model = None
default_model_path = "traffic_volume_model.pkl"

if uploaded_model is not None:
    try:
        model = load_model_uploaded(uploaded_model)
        st.sidebar.success("Loaded model from uploaded file")
    except Exception as e:
        st.sidebar.error(str(e))
else:
    if os.path.exists(default_model_path):
        try:
            model = load_model_from_path(default_model_path)
            st.sidebar.info(f"Loaded model from {default_model_path}")
        except Exception as e:
            st.sidebar.error(str(e))
    else:
        st.sidebar.warning(f"No model uploaded and {default_model_path} not found in project root.")

st.sidebar.markdown("---")

st.header("Input data")
input_type = st.radio("Input type", ["CSV file (batch)", "JSON object (single row)"], index=0)

data_df: Optional[pd.DataFrame] = None

if input_type == "CSV file (batch)":
    uploaded = st.file_uploader("Upload CSV file with feature columns", type=["csv"]) 
    if uploaded is not None:
        try:
            data_df = pd.read_csv(uploaded)
            st.write("Preview of input data:")
            st.dataframe(data_df.head())
        except Exception as e:
            st.error(f"Failed to read CSV: {e}")

else:
    json_text = st.text_area("Paste a JSON object representing a single row (e.g. {\"feature1\": 1, \"feature2\": 2})")
    if st.button("Load JSON"):
        if not json_text:
            st.error("Please paste a JSON object first.")
        else:
            try:
                parsed = json.loads(json_text)
                if isinstance(parsed, dict):
                    data_df = pd.DataFrame([parsed])
                    st.write("Loaded single-row input:")
                    st.dataframe(data_df)
                else:
                    st.error("JSON must be an object/dict representing a single row.")
            except Exception as e:
                st.error(f"Invalid JSON: {e}")

st.markdown("---")

def run_prediction(model, df: pd.DataFrame):
    # models typically expose predict or predict_proba
    if hasattr(model, "predict"):
        try:
            preds = model.predict(df)
            return preds
        except Exception as e:
            raise RuntimeError(f"Model.predict failed: {e}")
    else:
        raise RuntimeError("Loaded model has no `predict` method")

if st.button("Run prediction"):
    if model is None:
        st.error("No model available. Upload a .pkl model or place `traffic_volume_model.pkl` in the project root.")
    elif data_df is None:
        st.error("No input data provided. Upload CSV or paste JSON input.")
    else:
        try:
            preds = run_prediction(model, data_df)
            result_df = data_df.copy()
            result_df["prediction"] = preds
            st.success("Prediction complete")
            st.dataframe(result_df)

            # Allow download of results
            csv = result_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download results as CSV", data=csv, file_name="predictions.csv", mime="text/csv")
        except Exception as e:
            st.error(str(e))

st.markdown("---")
st.markdown("### Notes")
st.markdown(
    "- The uploaded CSV or JSON must contain the exact feature columns expected by the model.\n- If your model expects preprocessed features (scaler/encoder) include a pipeline in the saved model (recommended).\n- If predictions look wrong, check column order and dtypes."
)
