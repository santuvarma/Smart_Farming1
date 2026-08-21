from tkinter import filedialog
import tkinter as tk
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import os
import pandas as pd
from pathlib import Path

# Get the folder where major.py is located
SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(filename):
    # Check inside the current script directory
    if (SCRIPT_DIR / filename).exists():
        return SCRIPT_DIR / filename
    # Check inside the parent directory (Smart_Farming)
    elif (SCRIPT_DIR.parent / filename).exists():
        return SCRIPT_DIR.parent / filename
    else:
        raise FileNotFoundError(
            f"Could not locate '{filename}' in {SCRIPT_DIR} or {SCRIPT_DIR.parent}")


# Load datasets safely

FOLDER_PATH = os.path.dirname(os.path.abspath(__file__))

# Load files safely while skipping corrupted or extra-comma rows
crop_df = pd.read_csv(
    os.path.join(FOLDER_PATH, 'crop_yield.csv'),
    encoding='latin1',
    on_bad_lines='skip',
    engine='python'
)

weather_df = pd.read_csv(
    os.path.join(FOLDER_PATH, 'state_weather_data_1997_2020.csv'),
    encoding='latin1',
    on_bad_lines='skip',
    engine='python'
)

soil_df = pd.read_csv(
    os.path.join(FOLDER_PATH, 'state_soil_data.csv'),
    encoding='latin1',
    on_bad_lines='skip',
    engine='python'
)

print("All datasets successfully loaded without parser errors!")

# Get current script folder path
FOLDER_PATH = os.path.dirname(os.path.abspath(__file__))

# Load files using 'latin1' encoding to handle special characters
crop_df = pd.read_csv(os.path.join(
    FOLDER_PATH, 'crop_yield.csv'), encoding='latin1')
weather_df = pd.read_csv(os.path.join(
    FOLDER_PATH, 'state_weather_data_1997_2020.csv'), encoding='latin1')
soil_df = pd.read_csv(os.path.join(
    FOLDER_PATH, 'state_soil_data.csv'), encoding='latin1')

print("All datasets loaded successfully!")

# Hide the main tkinter root window
root = tk.Tk()
root.withdraw()

print("Please select your CSV files in the pop-up windows...")

# 1. Select crop_yield.csv
crop_path = filedialog.askopenfilename(
    title="Select crop_yield.csv",
    filetypes=[("CSV files", "*.csv")]
)
crop_df = pd.read_csv(crop_path)

# 2. Select state_weather_data_1997_2020.csv
weather_path = filedialog.askopenfilename(
    title="Select state_weather_data_1997_2020.csv",
    filetypes=[("CSV files", "*.csv")]
)
weather_df = pd.read_csv(weather_path)

# 3. Select state_soil_data.csv
soil_path = filedialog.askopenfilename(
    title="Select state_soil_data.csv",
    filetypes=[("CSV files", "*.csv")]
)
soil_df = pd.read_csv(soil_path)

print("All 3 datasets successfully loaded!")


def run_linear_regression():
    # 1. Load the datasets
    # Note: Ensure your terminal's working directory matches the folder containing these files
    try:
        crop_df = pd.read_csv(resolve_path('crop_yield.csv'))
        weather_df = pd.read_csv(resolve_path(
            'state_weather_data_1997_2020.csv'))
        soil_df = pd.read_csv(resolve_path('state_soil_data.csv'))
    except FileNotFoundError:
        print("Error: Could not find the data files. Please check your folder path.")
        return
    import os


# Get the directory where Major.py is saved
FOLDER_PATH = os.path.dirname(os.path.abspath(__file__))

# List all files currently inside the folder
all_files = os.listdir(FOLDER_PATH)
print("Files detected in folder:", all_files)

# Smart helper to locate matching CSV files


def get_csv_file(keyword):
    for filename in all_files:
        if keyword.lower() in filename.lower() and filename.endswith('.csv'):
            return os.path.join(FOLDER_PATH, filename)
    raise FileNotFoundError(
        f"Could not find a CSV file matching '{keyword}' in {FOLDER_PATH}")


# Load datasets dynamically
try:
    crop_df = pd.read_csv(get_csv_file('crop'))
    weather_df = pd.read_csv(get_csv_file('weather'))
    soil_df = pd.read_csv(get_csv_file('soil'))
    print("\n>>> All 3 datasets successfully loaded! <<<\n")
except Exception as e:
    print(f"\nError: {e}")

    # 2. Merge the data into a single DataFrame
    df = pd.merge(crop_df, weather_df, on=['state', 'year'], how='inner')
    df = pd.merge(df, soil_df, on=['state'], how='inner')

    # Drop missing values to prevent fitting errors
    df = df.dropna().reset_index(drop=True)

    # 3. Safely encode categorical variables (Avoids Pandas/VS Code assignment warnings)
    df = df.assign(
        crop_encoded=df['crop'].astype('category').cat.codes,
        season_encoded=df['season'].astype('category').cat.codes,
        state_encoded=df['state'].astype('category').cat.codes
    )

    # 4. Define features (independent variables) and target (dependent variable)
    features = [
        'crop_encoded', 'year', 'season_encoded', 'state_encoded', 'area',
        'fertilizer', 'pesticide', 'avg_temp_c', 'total_rainfall_mm',
        'avg_humidity_percent', 'N', 'P', 'K', 'pH'
    ]
    target = 'yield'

    X = df[features]
    y = df[target]

    # 5. Create the Training and Testing Splits (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 6. Initialize and Train the Linear Regression Model
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)

    # 7. Generate Predictions on the Testing Set
    y_pred = lr_model.predict(X_test)

    # 8. Calculate Performance Metrics
    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    # Display the results
    print("--- Linear Regression Model Results ---")
    print(f"R-Squared (R2) Score: {r2:.4f}")
    print(f"Mean Squared Error (MSE): {mse:.2f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")


# Execute the function
if __name__ == "__main__":
    run_linear_regression()
