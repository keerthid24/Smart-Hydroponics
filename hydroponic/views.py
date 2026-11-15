from django.shortcuts import render
from .ml_model import detect_anomalies


def home(request):
    result = None

    if request.method == "POST":
        try:
            sensor_data = {
                'pH': float(request.POST.get('pH', '')),
                'TDS': float(request.POST.get('TDS', '')),
                'water_level': float(request.POST.get('water_level', '')),
                'DHT_temp': float(request.POST.get('DHT_temp', '')),
                'DHT_humidity': float(request.POST.get('DHT_humidity', '')),
                'water_temp': float(request.POST.get('water_temp', ''))
            }

            prediction = detect_anomalies([sensor_data])[0]

            if prediction == 1:
                result = "Normal Condition"
            else:
                result = "Anomaly Detected"

        except (ValueError, TypeError):
            result = "Please enter valid sensor readings."

    return render(request, 'index.html', {'result': result})