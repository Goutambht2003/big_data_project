from flask import Flask, render_template, request
import pandas as pd, joblib, numpy as np, tensorflow as tf

app = Flask(__name__)
rf = joblib.load("ml/models/rf_model.pkl")
lstm = tf.keras.models.load_model("ml/models/lstm_model.h5")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            N = float(request.form["N"])
            P = float(request.form["P"])
            K = float(request.form["K"])
            pH = float(request.form["pH"])
            moisture = float(request.form["moisture"])
            temperature = float(request.form["temperature"])
            rainfall = float(request.form["rainfall"])
            humidity = float(request.form["humidity"])

            npk_ratio = (N + P + K) / 3
            drought_index = rainfall / (temperature + 1)

            # Use average NDVI for prediction (can later be dynamic)
            ndvi = 0.65  # default assumed value

            features = np.array([[N, P, K, pH, moisture, temperature,
                                  rainfall, humidity, npk_ratio, drought_index, ndvi]])

            rf_pred = rf.predict(features)[0]

            lstm_input = features.reshape((1, 1, features.shape[1]))
            lstm_pred = lstm.predict(lstm_input)[0][0]

            prediction = round((rf_pred + lstm_pred) / 2, 2)
        except:
            prediction = "Invalid input. Please enter numeric values only."

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
