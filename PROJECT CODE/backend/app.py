from flask import Flask, request, jsonify
from flask_cors import CORS
from model import predict_stress

app = Flask(__name__)
CORS(app)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = [
        float(data["rmssd"]),
        float(data["sdnn"]),
        float(data["lf_hf"]),
        float(data["mean_rr"]),
        float(data["pnn50"])
    ]

    stress = predict_stress(features)

    suggestions = {
        "Low": "You are relaxed. Maintain healthy routines and sleep well.",
        "Moderate": "Take short breaks, practice deep breathing or light exercise.",
        "High": "High stress detected! Practice meditation, breathing exercises, and rest."
    }

    return jsonify({
        "stress_level": stress,
        "recommendation": suggestions[stress]
    })

if __name__ == "__main__":
    app.run(debug=True)
