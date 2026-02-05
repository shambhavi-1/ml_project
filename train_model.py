import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import joblib
import os

# Load dataset
df = pd.read_csv('../gold_price_forecasting_dataset.csv')

# Sort by date
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

# Create target column (next day's close price)
df['target'] = df['close'].shift(-1)
df = df.dropna()

# Features
features = ['open', 'high', 'low', 'close', 'volume', 'ma_7', 'ma_30', 'ma_90',
           'volatility_7', 'volatility_30', 'rsi', 'macd', 'macd_signal', 'bb_upper', 'bb_lower']

X = df[features]
y = df['target']

# Time series split (80% train, 20% test)
tscv = TimeSeriesSplit(n_splits=5)
train_indices, test_indices = [], []

for train_index, test_index in tscv.split(X):
    train_indices = train_index
    test_indices = test_index

X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Ridge Regression
model = Ridge(alpha=1.0)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"RMSE: {rmse:.2f}")

# Save model and scaler
joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("Model and scaler saved successfully!")
