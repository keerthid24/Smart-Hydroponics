import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURES = ['pH', 'EC', 'Temperature', 'Humidity']

MODEL_PATHS = {
    'Isolation Forest': BASE_DIR / 'models' / 'isolation_forest_model.pkl',
    'Local Outlier Factor': BASE_DIR / 'models' / 'local_outlier_factor_model.pkl',
    'One-Class SVM': BASE_DIR / 'models' / 'one-class_svm_model.pkl',
    'Elliptic Envelope': BASE_DIR / 'models' / 'elliptic_envelope_model.pkl'
}

models = {
    name: joblib.load(path)
    for name, path in MODEL_PATHS.items()
}


def detect_all_algorithms(sensor_data):

    data = pd.DataFrame([sensor_data], columns=FEATURES)

    results = {}

    for name, model in models.items():

        prediction = model.predict(data)[0]

        if prediction == 1:
            results[name] = "Normal"
        else:
            results[name] = "Anomaly Detected"

    return results