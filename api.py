import os
import sys
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

app = FastAPI(title="Smart Farming Yield Prediction API")

# -----------------------------
# 1. Request Body Model
# -----------------------------


class FarmInput(BaseModel):
    state: str = "Goa"
    crop: str = "Rice"
    season: str = "Kharif"
    area: float = 10.0
    fertilizer: float = 500.0
    pesticide: float = 50.0
    rainfall: float = 1000.0


# -----------------------------
# 2. Load Data & Train Model ONCE
# -----------------------------
def load_dataset():
    file_path = "crop_yield.csv"
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Missing dataset: {file_path}")

    df = pd.read_csv(file_path, encoding="latin1",
                     engine="python", on_bad_lines="skip")
    df.columns = df.columns.str.strip().str.lower()

    yield_col = [c for c in df.columns if "yield" in c]
    if not yield_col:
        raise ValueError("Yield column not found in dataset")

    df.rename(columns={yield_col[0]: "yield"}, inplace=True)
    df["yield"] = pd.to_numeric(df["yield"], errors="coerce")
    df = df.dropna(subset=["yield"])

    return df


def train_model(df):
    X = df.drop(columns=["yield"])
    y = df["yield"]

    # Encode categorical columns
    cat_cols = X.select_dtypes(include=["string", "category"]).columns
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    # Convert all to float
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Impute missing values
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_imp, y)

    return model, imputer, X.columns.tolist()


# Load everything once at startup
try:
    dataset = load_dataset()
    model, imputer, feature_cols = train_model(dataset)
except Exception as e:
    print(f"Startup error: {e}")
    sys.exit(1)


# -----------------------------
# 3. API Routes
# -----------------------------
@app.get("/")
def home():
    return {"status": "Online", "system": "Smart Farming ML Prediction Engine"}


@app.post("/predict")
def predict_yield(data: FarmInput):

    # Build input vector with default medians
    defaults = {col: float(dataset[col].median()) if col in dataset.columns else 0.0
                for col in feature_cols}

    input_dict = {col: defaults.get(col, 0.0) for col in feature_cols}

    # Override numeric fields
    for key, val in {
        "area": data.area,
        "fertilizer": data.fertilizer,
        "pesticide": data.pesticide,
        "rainfall": data.rainfall,
        "annual_rainfall": data.rainfall
    }.items():
        if key in input_dict:
            input_dict[key] = float(val)

    # Activate dummy flags safely
    for flag in [
        f"state_{data.state}",
        f"crop_{data.crop}",
        f"season_{data.season}"
    ]:
        if flag in input_dict:
            input_dict[flag] = 1.0

    # Create DataFrame
    input_df = pd.DataFrame([input_dict])[feature_cols]

    # Impute
    input_imp = imputer.transform(input_df)

    # Predict
    prediction = float(model.predict(input_imp)[0])

    pd.set_option("future.select_dtypes_object", False)

    return {
        "predicted_yield": round(prediction, 2),
        "unit": "units/hectare",
        "input_summary": data.dict()
    }
