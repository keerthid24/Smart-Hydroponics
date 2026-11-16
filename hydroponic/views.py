from django.shortcuts import render, redirect
from .ml_model import detect_all_algorithms


def home(request):
    if request.method == "POST":
        try:
            sensor_data = {
                'pH': float(request.POST.get('pH')),
                'EC': float(request.POST.get('EC')),
                'Temperature': float(request.POST.get('Temperature')),
                'Humidity': float(request.POST.get('Humidity'))
            }

            results = detect_all_algorithms(sensor_data)

            request.session['sensor_data'] = sensor_data
            request.session['results'] = results

            return redirect('results')

        except (ValueError, TypeError):
            return render(request, 'index.html', {
                'error': 'Please enter valid sensor readings.'
            })

    return render(request, 'index.html')


def results(request):
    results = request.session.get('results')

    if not results:
        return redirect('home')

    return render(request, 'results.html', {
        'results': results
    })


def graphs(request):
    sensor_data = request.session.get('sensor_data')
    results = request.session.get('results')

    if not sensor_data:
        return redirect('home')

    return render(request, 'graphs.html', {
        'sensor_data': sensor_data,
        'results': results
    })