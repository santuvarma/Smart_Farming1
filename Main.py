import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score
)


def main():
    print("==========================================")
    print("   SMART FARMING ML PIPELINE INITIALIZED  ")
    print("==========================================")

    files = {
        'crop': 'crop_yield.csv',
        'soil': 'state_soil_data.csv',
        'weather': 'state_weather_data_1997_2020.csv'
    }

    for key, filepath in files.items():
        if not os.path.exists(filepath):
            print(f"\n[!] ERROR: File '{filepath}' was not found!")
            sys.exit(1)

    print("\n[1/5] Loading datasets...")
    try:
        try:
            crop = pd.read_excel(files['crop'])
        except Exception:
            crop = pd.read_csv(
                files['crop'], encoding='latin1', engine='python', on_bad_lines='skip')

        soil = pd.read_csv(files['soil'], encoding='latin1',
                           engine='python', on_bad_lines='skip')
        weather = pd.read_csv(
            files['weather'], encoding='latin1', engine='python', on_bad_lines='skip')
    except Exception as e:
        print(f"\n[!] Error loading CSV files: {e}")
        sys.exit(1)

    # Clean column headers
    for d in [crop, soil, weather]:
        d.columns = d.columns.str.strip().str.lower()

    # Smart search for the target 'yield' column
    yield_cols = [col for col in crop.columns if 'yield' in col]
    if yield_cols:
        crop.rename(columns={yield_cols[0]: 'yield'}, inplace=True)
    else:
        print("\n[!] ERROR: Target column 'yield' not found.")
        sys.exit(1)

    # Merge datasets
    merge_keys_cw = [k for k in ['state', 'year']
                     if k in crop.columns and k in weather.columns]
    merge_keys_cs = [k for k in ['state']
                     if k in crop.columns and k in soil.columns]

    df = crop.merge(weather, on=merge_keys_cw,
                    how='left') if merge_keys_cw else crop
    df = df.merge(soil, on=merge_keys_cs, how='left') if merge_keys_cs else df

    if 'production' in df.columns:
        df.drop(columns=['production'], inplace=True)

    df['yield'] = pd.to_numeric(df['yield'], errors='coerce')
    df = df.dropna(subset=['yield'])

    df_raw = df.copy()

    print("\n[2/5] Cleaning data and preparing feature set...")

    X = df.drop(columns=['yield'])
    y = df['yield']

    text_cols = X.select_dtypes(
        include=['object', 'category', 'string']).columns.tolist()
    if text_cols:
        X = pd.get_dummies(X, columns=text_cols, drop_first=True, dtype=int)

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    median_yield = y.median()
    y_class = (y > median_yield).astype(int)

    X_train, X_test, y_train, y_test, y_train_class, y_test_class = train_test_split(
        X, y, y_class, test_size=0.2, random_state=42
    )

    imputer = SimpleImputer(strategy='median')
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    print("\n[3/5] Training Regression & Classification Models...")

    # Regression
    dt_reg = DecisionTreeRegressor(random_state=42).fit(X_train_imp, y_train)
    rf_reg = RandomForestRegressor(
        n_estimators=100, random_state=42).fit(X_train_imp, y_train)
    mlp_reg = MLPRegressor(hidden_layer_sizes=(
        64, 32), max_iter=1000, random_state=42).fit(X_train_scaled, y_train)

    # Classification
    dt_clf = DecisionTreeClassifier(
        random_state=42).fit(X_train_imp, y_train_class)
    rf_clf = RandomForestClassifier(
        n_estimators=100, random_state=42).fit(X_train_imp, y_train_class)
    mlp_clf = MLPClassifier(hidden_layer_sizes=(
        64, 32), max_iter=1000, random_state=42).fit(X_train_scaled, y_train_class)

    # Performance Scores
    r2_scores = [
        r2_score(y_test, dt_reg.predict(X_test_imp)),
        r2_score(y_test, rf_reg.predict(X_test_imp)),
        r2_score(y_test, mlp_reg.predict(X_test_scaled))
    ]
    acc_scores = [
        accuracy_score(y_test_class, dt_clf.predict(X_test_imp)),
        accuracy_score(y_test_class, rf_clf.predict(X_test_imp)),
        accuracy_score(y_test_class, mlp_clf.predict(X_test_scaled))
    ]

    print("\n[4/5] Performance Evaluated Successfully.")

    print("\n[5/5] Generating Visualizations Dashboard...")

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    fig.suptitle('Smart Farming Machine Learning Analytics',
                 fontsize=16, fontweight='bold')

    models = ['Decision Tree', 'Random Forest', 'Neural Net']
    x_pos = np.arange(len(models))
    width = 0.35

    axes[0, 0].bar(x_pos - width/2, r2_scores, width,
                   label='R² Score (Reg)', color='#2b5c8f')
    axes[0, 0].bar(x_pos + width/2, acc_scores, width,
                   label='Accuracy (Clf)', color='#d95f02')
    axes[0, 0].set_title('1. Model Performance Comparison', fontweight='bold')
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels(models)
    axes[0, 0].set_ylabel('Score (0 to 1)')
    axes[0, 0].set_ylim(0, 1.1)
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', linestyle='--', alpha=0.5)

    importances = rf_reg.feature_importances_
    indices = np.argsort(importances)[::-1][:8]
    axes[0, 1].barh(range(8), importances[indices][::-1],
                    color='#2ca02c', align='center')
    axes[0, 1].set_yticks(range(8))
    axes[0, 1].set_yticklabels([X.columns[i] for i in indices][::-1])
    axes[0, 1].set_title('2. Top Yield Feature Drivers', fontweight='bold')
    axes[0, 1].set_xlabel('Relative Importance')

    if 'year' in df_raw.columns:
        yearly_yield = df_raw.groupby('year')['yield'].mean().reset_index()
        axes[0, 2].plot(yearly_yield['year'], yearly_yield['yield'],
                        marker='o', color='#e31a1c', linewidth=2)
        axes[0, 2].set_title('3. Mean Crop Yield Over Time', fontweight='bold')
        axes[0, 2].set_xlabel('Year')
        axes[0, 2].set_ylabel('Mean Yield')
        axes[0, 2].grid(True, linestyle='--', alpha=0.6)
    else:
        axes[0, 2].text(0.5, 0.5, 'Year column not available',
                        ha='center', va='center')

    sample_n = 30
    y_test_sample = y_test.iloc[:sample_n].values
    y_pred_sample = rf_reg.predict(X_test_imp[:sample_n])

    axes[1, 0].plot(range(sample_n), y_test_sample, label='Actual Yield',
                    color='black', linewidth=2, linestyle='--')
    axes[1, 0].plot(range(sample_n), y_pred_sample,
                    label='RF Predicted', color='#1f78b4', linewidth=2)
    axes[1, 0].set_title(
        '4. Actual vs. Predicted Yield (30 Test Samples)', fontweight='bold')
    axes[1, 0].set_xlabel('Sample Index')
    axes[1, 0].set_ylabel('Yield')
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle=':', alpha=0.6)

    class_counts = pd.Series(y_class).value_counts()
    axes[1, 1].pie(
        class_counts,
        labels=['Low Yield', 'High Yield'],
        autopct='%1.1f%%',
        colors=['#ff9999', '#66b3ff'],
        startangle=90,
        explode=(0.05, 0)
    )
    axes[1, 1].set_title(
        '5. High vs. Low Yield Target Split', fontweight='bold')

    if 'crop' in df_raw.columns:
        top_crops = df_raw['crop'].value_counts().head(5)
        other_count = df_raw['crop'].value_counts().iloc[5:].sum()
        if other_count > 0:
            top_crops['Others'] = other_count
        axes[1, 2].pie(
            top_crops,
            labels=top_crops.index,
            autopct='%1.1f%%',
            colors=plt.cm.Paired(np.linspace(0, 1, len(top_crops))),
            startangle=140
        )
        axes[1, 2].set_title(
            '6. Crop Distribution in Dataset', fontweight='bold')
    else:
        axes[1, 2].text(0.5, 0.5, 'Crop column not available',
                        ha='center', va='center')

    plt.tight_layout(rect=(0, 0, 1, 0.96))

    plt.savefig('smart_farming_analytics_dashboard.png', dpi=300)
    print("\n-> Dashboard image saved successfully as 'smart_farming_analytics_dashboard.png'!")

    print("-> Displaying plot window...")
    plt.show()


if __name__ == "__main__":
    main()
