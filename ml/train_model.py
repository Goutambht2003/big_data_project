import pandas as pd, joblib, numpy as np, tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import os
from tensorflow.keras.losses import MeanSquaredError

# ✅ Ensure model directory exists
os.makedirs("ml/models", exist_ok=True)

# ✅ Load datasets
soil = pd.read_csv("data/soil_data.csv")
weather = pd.read_csv("data/weather_data.csv")
yield_data = pd.read_csv("data/crop_yield_data.csv")
ndvi = pd.read_csv("data/ndvi_data.csv")

# ✅ Merge all datasets
data = soil.merge(weather, on="field_id")\
           .merge(yield_data, on="field_id")\
           .merge(ndvi, on="field_id")

# ✅ Feature engineering
data["NPK_ratio"] = (data["N"] + data["P"] + data["K"]) / 3
data["drought_index"] = data["rainfall"] / (data["temperature"] + 1)

features = ["N", "P", "K", "pH", "moisture", "temperature", "rainfall",
            "humidity", "NPK_ratio", "drought_index", "ndvi"]
X, y = data[features], data["yield"]

# ✅ Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Train Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
joblib.dump(rf, "ml/models/rf_model.pkl")

# ✅ Train LSTM model
X_seq = np.array(X).reshape((X.shape[0], 1, X.shape[1]))
y_seq = np.array(y)

lstm = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, activation='relu', input_shape=(1, X.shape[1])),
    tf.keras.layers.Dense(1)
])

lstm.compile(optimizer='adam', loss=MeanSquaredError(), metrics=['mse'])
lstm.fit(X_seq, y_seq, epochs=50, verbose=0)
lstm.save("ml/models/lstm_model.h5")

# ✅ Show some predictions
y_pred = rf.predict(X_test)
print("\n📊 Sample Predictions:")
for pred, actual in zip(y_pred[:5], y_test[:5]):
    print(f"Predicted: {pred:.2f} tons/ha | Actual: {actual:.2f} tons/ha")

print("\n✅ Models trained and saved successfully.")
