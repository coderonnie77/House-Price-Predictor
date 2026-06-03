import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import shap
import matplotlib.pyplot as plt
import joblib
import os

# Ensure the output model directory exists so joblib doesn't crash
os.makedirs('model', exist_ok=True)

# ── 1. Load data ──────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv('data/train.csv')
print(f"Dataset shape: {df.shape}")

# ── 2. Select features ────────────────────────────────────────────────────────
# FIXED: Column names updated to match the exact Kaggle dataset format (no spaces/slashes)
FEATURES = [
    'OverallQual',     # Overall quality rating (1-10)
    'GrLivArea',       # Above ground living area sq ft
    'GarageCars',      # Garage capacity
    'TotalBsmtSF',     # Total basement sq ft
    '1stFlrSF',        # First floor sq ft
    'YearBuilt',       # Year house was built
    'YearRemodAdd',    # FIXED: Changed from 'YearRemod/Add'
    'FullBath',        # Full bathrooms
    'TotRmsAbvGrd',    # Total rooms above ground
    'Fireplaces',      # Number of fireplaces
    'LotArea',         # Lot size in sq ft
    'Neighborhood',    # Neighborhood (categorical)
]
TARGET = 'SalePrice'

df = df[FEATURES + [TARGET]].copy()
print(f"Working with {len(FEATURES)} features")

# ── 3. Handle missing values ──────────────────────────────────────────────────
print(f"Missing values before cleaning: {df.isnull().sum().sum()}")

# Fill numeric missing values with median
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical missing values with mode
categorical_cols = df.select_dtypes(include=['object', 'category']).columns
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print(f"Missing values after cleaning: {df.isnull().sum().sum()}")

# ── 4. Encode categorical features ───────────────────────────────────────────
le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col].astype(str))
    print(f"Encoded: {col}")

# FIXED: Removed '../' because your terminal sits in the parent folder
joblib.dump(le, 'model/label_encoder.pkl')

# ── 5. Feature engineering ────────────────────────────────────────────────────
# FIXED: Matching column string names perfectly with no spaces
df['House Age'] = 2026 - df['YearBuilt']
df['Years Since Remodel'] = 2026 - df['YearRemodAdd']
df['Total SF'] = df['GrLivArea'] + df['TotalBsmtSF'] 

FEATURES = FEATURES + ['House Age', 'Years Since Remodel', 'Total SF']
print(f"Features after engineering: {len(FEATURES)}")

# ── 6. Prepare X and y ────────────────────────────────────────────────────────
X = df[FEATURES]
y = np.log1p(df[TARGET])  # log transform target — reduces impact of outliers

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# ── 7. Train models & compare ─────────────────────────────────────────────────
print("\nTraining models...")

# Random Forest
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='r2')
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)
print(f"Random Forest  — R²: {rf_r2:.3f}, RMSE (log): {rf_rmse:.4f}, CV R²: {rf_scores.mean():.3f}")

# XGBoost
# FIXED: Removed early_stopping_rounds from the constructor here so cross_val_score doesn't crash
xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0
)

print("Running XGBoost Cross-Validation...")
xgb_scores = cross_val_score(xgb_model, X_train, y_train, cv=5, scoring='r2')

# Now apply early stopping ONLY for the final full training execution
xgb_model.set_params(early_stopping_rounds=50)

print("Fitting final XGBoost model...")
xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=False
)

xgb_pred = xgb_model.predict(X_test)
xgb_rmse = np.sqrt(mean_squared_error(y_test, xgb_pred))
xgb_r2 = r2_score(y_test, xgb_pred)
print(f"XGBoost        — R²: {xgb_r2:.3f}, RMSE (log): {xgb_rmse:.4f}, CV R²: {xgb_scores.mean():.3f}")

# ── 8. Convert back to dollar RMSE for reporting ──────────────────────────────
xgb_pred_dollars = np.expm1(xgb_pred)
y_test_dollars = np.expm1(y_test)
rmse_dollars = np.sqrt(mean_squared_error(y_test_dollars, xgb_pred_dollars))
print(f"\nXGBoost RMSE in dollars: ${rmse_dollars:,.0f}")
print(f"XGBoost R²: {xgb_r2:.3f}")

# ── 9. SHAP feature importance ────────────────────────────────────────────────
print("\nGenerating SHAP plot...")
explainer = shap.Explainer(xgb_model)
shap_values = explainer(X_test[:100])  # use 100 samples for speed

plt.figure()
shap.summary_plot(shap_values, X_test[:100], show=False)
plt.tight_layout()
# FIXED: Removed '../' relative path jumping
plt.savefig('model/shap_importance.png', dpi=100, bbox_inches='tight')
plt.close()
print("SHAP plot saved to model/shap_importance.png")

# ── 10. Save the best model ───────────────────────────────────────────────────
# FIXED: Saved directly to workspace relative target paths
joblib.dump(xgb_model, 'model/xgb_model.pkl')
joblib.dump(list(X.columns), 'model/feature_names.pkl')

# Save neighborhood categories for the app dropdown
neighborhoods = sorted(df['Neighborhood'].unique().tolist())
joblib.dump(neighborhoods, 'model/neighborhoods.pkl')

print("\nModel saved to model/xgb_model.pkl")
print("Training complete!")