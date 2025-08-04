import pandas as pd
import numpy as np
import os

# ✅ Ensure data folder exists
os.makedirs("data", exist_ok=True)

# ✅ Simulate data for 10 fields
num_fields = 10
np.random.seed(42)

data = {
    "field_id": list(range(1, num_fields + 1)),
    "N": np.random.randint(50, 150, size=num_fields),
    "P": np.random.randint(30, 90, size=num_fields),
    "K": np.random.randint(30, 90, size=num_fields),
    "pH": np.round(np.random.uniform(5.5, 7.5, size=num_fields), 2),
    "moisture": np.round(np.random.uniform(20, 40, size=num_fields), 2),
    "temperature": np.round(np.random.uniform(22, 38, size=num_fields), 2),
    "rainfall": np.round(np.random.uniform(50, 200, size=num_fields), 2),
    "humidity": np.round(np.random.uniform(40, 80, size=num_fields), 2),
    "ndvi": np.round(np.random.uniform(0.4, 0.9, size=num_fields), 2)
}

df = pd.DataFrame(data)
df.to_csv("data/simulated_input_data.csv", index=False)

print("✅ Simulated input data with NDVI saved to 'data/simulated_input_data.csv'")
print(df)
