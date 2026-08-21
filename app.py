import os
import logging
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

# -----------------------------
# MUST BE FIRST STREAMLIT CALL
# -----------------------------
st.set_page_config(
    page_title="Smart Farming Yield Predictor",
    page_icon="🌾",
    layout="wide"
)

# -----------------------------
# Silence warnings/logs
# -----------------------------
warnings.filterwarnings("ignore")
logging.getLogger("streamlit").setLevel(logging.ERROR)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>
.main-header {
    font-size: 30px;
    font-weight: bold;
    color: #2E7D32;
    text-align: center;
    margin-bottom: 5px;
}
.sub-header {
    font-size: 15px;
    color: #555555;
    text-align: center;
    margin-bottom: 25px;
}
metric-card {
        background-color: #F1F8E9 !important;
        padding: 18px !important;
        border-radius: 8px !important;
        border-left: 5px solid #2E7D32 !important;
        margin-top: 0 !important;
    }
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load + Train Models
# -----------------------------


@st.cache_resource
def load_and_train():
    files = {
        "crop": "crop_yield.csv",
        "soil": "state_soil_data.csv",
        "weather": "state_weather_data_1997_2020.csv"
    }

    # Check files
    for f in files.values():
        if not os.path.exists(f):
            return None, f"Missing file: {f}"

    # Load safely
    try:
        try:
            crop = pd.read_excel(files["crop"])
        except:
            crop = pd.read_csv(
                files["crop"], on_bad_lines="skip", encoding="latin1")

        soil = pd.read_csv(
            files["soil"], on_bad_lines="skip", encoding="latin1")
        weather = pd.read_csv(
            files["weather"], on_bad_lines="skip", encoding="latin1")
    except Exception as e:
        return None, f"Error loading files: {e}"

    # Normalize columns
    for df in [crop, soil, weather]:
        df.columns = df.columns.str.strip().str.lower()

    # Identify yield column
    yield_cols = [c for c in crop.columns if "yield" in c]
    if not yield_cols:
        return None, "No yield column found in crop_yield.csv"

    crop.rename(columns={yield_cols[0]: "yield"}, inplace=True)

    # Dropdown values
    states = sorted(crop["state"].dropna().astype(
        str).unique()) if "state" in crop.columns else []
    crops = sorted(crop["crop"].dropna().astype(
        str).unique()) if "crop" in crop.columns else []
    seasons = sorted(crop["season"].dropna().astype(
        str).unique()) if "season" in crop.columns else []

    # Merge datasets
    merge_cw = [c for c in ["state", "year"]
                if c in crop.columns and c in weather.columns]
    merge_cs = [c for c in ["state"]
                if c in crop.columns and c in soil.columns]

    df = crop.merge(weather, on=merge_cw,
                    how="left") if merge_cw else crop.copy()
    df = df.merge(soil, on=merge_cs, how="left") if merge_cs else df

    if "production" in df.columns:
        df.drop(columns=["production"], inplace=True)

    df["yield"] = pd.to_numeric(df["yield"], errors="coerce")
    df = df.dropna(subset=["yield"])

    X = df.drop(columns=["yield"])
    y = df["yield"]

    # Encode categorical
    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    # Convert all to float
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)

    defaults = {col: float(X[col].median()) for col in X.columns}

    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    median_yield = float(y.median())
    y_class = (y > median_yield).astype(int)

    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_reg.fit(X_imp, y)

    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(X_imp, y_class)

    return {
        "rf_reg": rf_reg,
        "rf_clf": rf_clf,
        "imputer": imputer,
        "feature_cols": X.columns.tolist(),
        "states": states,
        "crops": crops,
        "seasons": seasons,
        "defaults": defaults,
        "median_yield": median_yield
    }, None


# -----------------------------
# UI Headers
# -----------------------------
st.markdown('<div class="main-header">🌾 Smart Farming Crop Yield Predictor</div>',
            unsafe_allow_html=True)
st.markdown('<div class="sub-header">Machine Learning Decision Support System for Precision Agriculture</div>', unsafe_allow_html=True)

with st.spinner("Loading ML models..."):
    pipeline, err = load_and_train()

if err:
    st.error(err)
    st.stop()

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("📋 Agricultural Inputs")

selected_state = st.sidebar.selectbox(
    "State", pipeline["states"] or ["Default"])
selected_crop = st.sidebar.selectbox("Crop", pipeline["crops"] or ["Default"])
selected_season = st.sidebar.selectbox(
    "Season", pipeline["seasons"] or ["Default"])

defaults = pipeline["defaults"]

area_val = st.sidebar.number_input(
    "Area (ha)", min_value=0.1, value=float(defaults.get("area", 10.0)))
fertilizer_val = st.sidebar.number_input(
    "Fertilizer (kg)", min_value=0.0, value=float(defaults.get("fertilizer", 500.0)))
pesticide_val = st.sidebar.number_input(
    "Pesticide (kg)", min_value=0.0, value=float(defaults.get("pesticide", 50.0)))

rain_val = st.sidebar.slider(
    "Annual Rainfall (mm)",
    min_value=0.0,
    max_value=3000.0,
    value=float(defaults.get("annual_rainfall", 1000.0))
)

# -----------------------------
# Main Output
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📌 Selected Inputs")
    st.write(f"State: **{selected_state}**")
    st.write(f"Crop: **{selected_crop}**")
    st.write(f"Season: **{selected_season}**")
    st.write(f"Area: **{area_val} ha**")
    st.write(f"Fertilizer: **{fertilizer_val} kg**")
    st.write(f"Pesticide: **{pesticide_val} kg**")
    st.write(f"Rainfall: **{rain_val} mm**")

    predict_btn = st.button("🚀 Run Prediction Model")

with col2:
    st.subheader("📊 Yield Prediction")

    if predict_btn:
        input_dict = {col: 0.0 for col in pipeline["feature_cols"]}

        # Fill defaults
        for col, val in defaults.items():
            if col in input_dict:
                input_dict[col] = float(val)

        # Override with user values
        for key, val in {
            "area": area_val,
            "fertilizer": fertilizer_val,
            "pesticide": pesticide_val,
            "rainfall": rain_val,
            "annual_rainfall": rain_val
        }.items():
            if key in input_dict:
                input_dict[key] = float(val)

        # Dummy flags
        for flag in [
            f"state_{selected_state}",
            f"crop_{selected_crop}",
            f"season_{selected_season}"
        ]:
            if flag in input_dict:
                input_dict[flag] = 1.0

        df_input = pd.DataFrame([input_dict])[pipeline["feature_cols"]]
        df_imp = pipeline["imputer"].transform(df_input)

        y_pred = pipeline["rf_reg"].predict(df_imp)[0]
        y_class = pipeline["rf_clf"].predict(df_imp)[0]
        y_prob = pipeline["rf_clf"].predict_proba(df_imp)[0]

        st.markdown(
            f"""
            <div class="metric-card">
                <h4 style="margin:0;">Predicted Yield</h4>
                <h2 style="margin:0;">{y_pred:.2f} units/ha</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

        if y_class == 1:
            st.success(f"High Yield (Confidence: {y_prob[1]*100:.1f}%)")
        else:
            st.warning(f"Low Yield (Confidence: {y_prob[0]*100:.1f}%)")
