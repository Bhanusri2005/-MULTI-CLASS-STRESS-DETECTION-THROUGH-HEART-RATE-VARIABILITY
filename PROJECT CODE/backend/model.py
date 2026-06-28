import joblib
import numpy as np

model, encoder = joblib.load("stress_model.pkl")

def predict_stress(features):
    features = np.array(features).reshape(1, -1)
    prediction = model.predict(features)
    stress_label = encoder.inverse_transform(prediction)[0]
    return stress_label
