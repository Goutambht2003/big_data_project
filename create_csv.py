import pandas as pd, os

os.makedirs("data", exist_ok=True)

soil_data = {
    "field_id": [1,2,3,4,5],
    "N": [90,60,70,80,65],
    "P": [40,50,45,55,38],
    "K": [50,40,60,45,55],
    "pH": [6.5,6.8,7.0,6.2,6.7],
    "moisture": [30,25,35,20,28]
}
pd.DataFrame(soil_data).to_csv("data/soil_data.csv", index=False)

weather_data = {
    "field_id": [1,2,3,4,5],
    "temperature": [28,30,26,32,29],
    "rainfall": [220,180,250,150,200],
    "humidity": [65,60,70,55,62]
}
pd.DataFrame(weather_data).to_csv("data/weather_data.csv", index=False)

yield_data = {
    "field_id": [1,2,3,4,5],
    "crop": ["Wheat","Rice","Corn","Wheat","Rice"],
    "yield": [3.2,2.8,3.6,2.9,3.1]
}
pd.DataFrame(yield_data).to_csv("data/crop_yield_data.csv", index=False)

print("✅ CSV files created in 'data/' folder")
