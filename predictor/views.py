from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
import json
import joblib
import numpy as np
import os

# Load model and scaler at startup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, 'model.pkl')
scaler_path = os.path.join(BASE_DIR, 'scaler.pkl')

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
except FileNotFoundError:
    model = None
    scaler = None

@csrf_exempt
@require_http_methods(["POST"])
def predict_price(request):
    if model is None or scaler is None:
        return JsonResponse({'error': 'Model not loaded'}, status=500)

    try:
        data = json.loads(request.body)
        features = [
            data['open'], data['high'], data['low'], data['close'], data['volume'],
            data['ma_7'], data['ma_30'], data['ma_90'],
            data['volatility_7'], data['volatility_30'],
            data['rsi'], data['macd'], data['macd_signal'],
            data['bb_upper'], data['bb_lower']
        ]
        
        # Scale features
        features_scaled = scaler.transform([features])
        
        # Predict
        prediction = model.predict(features_scaled)[0]
        
        return JsonResponse({'predicted_price': round(prediction, 2)})
    
    except KeyError as e:
        return JsonResponse({'error': f'Missing field: {str(e)}'}, status=400)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)
