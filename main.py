import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib
import shap
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    mean_absolute_error
)

from lightgbm import LGBMRegressor

# =========================================
# CREATE OUTPUT FOLDER
# =========================================

os.makedirs("outputs", exist_ok=True)

# =========================================
# LOAD DATA
# =========================================

print("\nLoading dataset...")

df = pd.read_csv("restaurants.csv")

print(df.head())

# =========================================
# BASIC INFORMATION
# =========================================

print("\nDataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# =========================================
# DATA CLEANING
# =========================================

print("\nCleaning data...")

df.drop_duplicates(inplace=True)

# Fill missing cuisines
df['Cuisines'] = df['Cuisines'].fillna("Unknown")

# Fill missing values
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

# =========================================
# FEATURE ENGINEERING
# =========================================

print("\nFeature engineering...")

# Cuisine Count
df['Cuisine Count'] = df['Cuisines'].apply(
    lambda x: len(str(x).split(','))
)

# Main Cuisine
df['Main Cuisine'] = df['Cuisines'].apply(
    lambda x: str(x).split(',')[0]
)

# Binary Mapping
binary_cols = [
    'Has Table booking',
    'Has Online delivery',
    'Is delivering now',
    'Switch to order menu'
]

for col in binary_cols:
    df[col] = df[col].map({
        'Yes': 1,
        'No': 0
    })

# Label Encoding
encoders = {}

cat_cols = [
    'City',
    'Currency',
    'Main Cuisine'
]

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# =========================================
# EXPLORATORY DATA ANALYSIS
# =========================================

print("\nGenerating charts...")

# 1. Rating Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Aggregate rating'], bins=20)
plt.title("Restaurant Rating Distribution")
plt.savefig("outputs/rating_distribution.png")
plt.close()

# 2. Online Delivery vs Rating
plt.figure(figsize=(8,5))
sns.boxplot(
    x=df['Has Online delivery'],
    y=df['Aggregate rating']
)
plt.title("Online Delivery vs Ratings")
plt.savefig("outputs/delivery_vs_rating.png")
plt.close()

# 3. Cost vs Rating
plt.figure(figsize=(8,5))
sns.scatterplot(
    x=df['Average Cost for two'],
    y=df['Aggregate rating']
)
plt.title("Cost vs Rating")
plt.savefig("outputs/cost_vs_rating.png")
plt.close()

# 4. Top Cities
top_cities = df['City'].value_counts().head(10)

plt.figure(figsize=(10,5))
top_cities.plot(kind='bar')
plt.title("Top Cities")
plt.savefig("outputs/top_cities.png")
plt.close()

# =========================================
# FEATURE SELECTION
# =========================================

features = [
    'City',
    'Average Cost for two',
    'Currency',
    'Has Table booking',
    'Has Online delivery',
    'Is delivering now',
    'Price range',
    'Votes',
    'Cuisine Count',
    'Main Cuisine'
]

target = 'Aggregate rating'

X = df[features]
y = df[target]

# =========================================
# TRAIN TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================
# MODEL TRAINING
# =========================================

print("\nTraining LightGBM Model...")

model = LGBMRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=8
)

model.fit(X_train, y_train)

# =========================================
# PREDICTIONS
# =========================================

preds = model.predict(X_test)

# =========================================
# EVALUATION
# =========================================

rmse = np.sqrt(mean_squared_error(y_test, preds))
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

print("\n========== MODEL PERFORMANCE ==========")

print(f"RMSE : {rmse:.3f}")
print(f"MAE  : {mae:.3f}")
print(f"R2   : {r2:.3f}")

# =========================================
# FEATURE IMPORTANCE
# =========================================

importance = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance:")
print(importance)

# Plot Feature Importance
plt.figure(figsize=(10,5))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance
)

plt.title("Feature Importance")
plt.savefig("outputs/feature_importance.png")
plt.close()

# =========================================
# EXPLAINABLE AI - SHAP
# =========================================

print("\nGenerating SHAP Explainability...")

explainer = shap.Explainer(model)

shap_values = explainer(X_test)

shap.summary_plot(
    shap_values,
    X_test,
    show=False
)

plt.savefig("outputs/shap_summary.png")
plt.close()

# =========================================
# SAVE MODEL
# =========================================

joblib.dump(model, "model.pkl")

print("\nModel saved as model.pkl")

# =========================================
# BUSINESS INSIGHTS
# =========================================

print("\n========== BUSINESS INSIGHTS ==========")

best_city = (
    df.groupby('City')['Aggregate rating']
    .mean()
    .idxmax()
)

print(f"\nBest Performing City Code: {best_city}")

online_delivery_rating = (
    df.groupby('Has Online delivery')
    ['Aggregate rating']
    .mean()
)

print("\nAverage Rating by Delivery:")
print(online_delivery_rating)

top_cuisine = (
    df['Main Cuisine']
    .value_counts()
    .head(5)
)

print("\nTop Cuisines:")
print(top_cuisine)

print("\nProject Completed Successfully!")