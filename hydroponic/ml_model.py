import joblib
import pandas as pd
from pathlib import Path

# Get the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load the trained Isolation Forest model
MODEL_PATH = BASE_DIR / "models" / "isolation_forest_model.pkl"

model = joblib.load(MODEL_PATH)

# Sensor features used during model training
FEATURES = [
    'pH',
    'TDS',
    'water_level',
    'DHT_temp',
    'DHT_humidity',
    'water_temp'
]

# Function to detect anomalies
def detect_anomalies(sensor_data):

    data = pd.DataFrame(sensor_data, columns=FEATURES)

    predictions = model.predict(data)

    return predictions