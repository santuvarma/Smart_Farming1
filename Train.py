import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import os
import pandas as pd

# Point working directory to the directory where this script is saved
os.chdir(os.path.dirname(os.path.abspath(__file__)))

crop_df = pd.read_csv('crop_yield.csv')
weather_df = pd.read_csv('state_weather_data_1997_2020.csv')
soil_df = pd.read_csv('state_soil_data.csv')


# Replace with the actual folder path where your files are saved
crop_df = pd.read_csv(
    r'C:\Users\santu\Desktop\Major Project\Smart_Farming\csv\crop_yield.csv')
weather_df = pd.read_csv(
    r'C:\Users\santu\Desktop\Major Project\Smart_Farming\csv\state_weather_data_1997_2020.csv')
soil_df = pd.read_csv(
    r'C:\Users\santu\Desktop\Major Project\Smart_Farming\csv\state_soil_data.csv')

# 1. Load Datasets
crop_df = pd.read_csv('crop_yield.csv')
weather_df = pd.read_csv('state_weather_data_1997_2020.csv')
soil_df = pd.read_csv('state_soil_data.csv')

# 2. Merge Datasets and Clean Missing Values
df = pd.merge(crop_df, weather_df, on=['state', 'year'], how='inner')
df = pd.merge(df, soil_df, on=['state'], how='inner')
df = df.dropna().reset_index(drop=True)

# 3. Categorical Encoding via .assign() (No VS Code Red Lines)
df = df.assign(
    crop_encoded=df['crop'].astype('category').cat.codes,
    season_encoded=df['season'].astype('category').cat.codes,
    state_encoded=df['state'].astype('category').cat.codes
)

# 4. Define Features & Target
features = [
    'crop_encoded', 'year', 'season_encoded', 'state_encoded', 'area',
    'fertilizer', 'pesticide', 'avg_temp_c', 'total_rainfall_mm',
    'avg_humidity_percent', 'N', 'P', 'K', 'pH'
]
target = 'yield'

X = df[features]
y = df[target]

# 5. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train Random Forest Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 7. Model Predictions & Evaluation
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"Model Accuracy (R² Score): {r2 * 100:.2f}%")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")

# 8. Visualizations
sns.set_theme(style="whitegrid")

# Bar Graph — Feature Importance
plt.figure(figsize=(10, 6))
feature_names = [
    'Crop', 'Year', 'Season', 'State', 'Area', 'Fertilizer', 'Pesticide',
    'Avg Temp', 'Rainfall', 'Humidity', 'Nitrogen', 'Phosphorus', 'Potassium', 'pH'
]
feat_imp = pd.DataFrame(
    {'Feature': feature_names, 'Importance': model.feature_importances_})
feat_imp = feat_imp.sort_values(by='Importance', ascending=False)

sns.barplot(x='Importance', y='Feature', data=feat_imp, palette='Blues_r')
plt.title('Feature Importance for Crop Yield Prediction',
          fontsize=14, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.tight_layout()
plt.savefig('bar_feature_importance.png')
plt.show()

# Line Graph — Actual vs Predicted Yield (Sample of 50 Records)
plt.figure(figsize=(12, 6))
sample_df = pd.DataFrame(
    {'Actual': y_test.values[:50], 'Predicted': y_pred[:50]}).reset_index(drop=True)

plt.plot(sample_df['Actual'], label='Actual Yield',
         color='#2b5c8f', marker='o', linewidth=2)
plt.plot(sample_df['Predicted'], label='Predicted Yield',
         color='#e74c3c', linestyle='--', marker='x', linewidth=2)
plt.title('Actual vs. Predicted Yield Comparison (Sample 50 Test Records)',
          fontsize=14, fontweight='bold')
plt.xlabel('Sample Index', fontsize=12)
plt.ylabel('Yield Value', fontsize=12)
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig('line_actual_vs_predicted.png')
plt.show()
