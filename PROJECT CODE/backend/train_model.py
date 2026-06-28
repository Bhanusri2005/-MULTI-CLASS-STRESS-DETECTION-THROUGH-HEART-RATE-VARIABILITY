import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# Load dataset
data = pd.read_csv("data/hrv_stress_dataset.csv")

X = data.drop("stress_level", axis=1)
y = data["stress_level"]

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Train model
model = RandomForestClassifier(
    n_estimators=150,
    random_state=42
)
model.fit(X, y_encoded)

# Save model
joblib.dump((model, encoder), "stress_model.pkl")

print("✅ Stress detection model trained successfully")
