# Gold Price Prediction App

A Django-based web application that predicts gold prices using machine learning models. The app provides a REST API for making predictions based on financial indicators and technical analysis features.

<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/c81f9e6e-be19-4185-a7de-a6d246e5cdde" />




## Features

- **Machine Learning Prediction**: Uses Ridge Regression model trained on historical gold price data
- **REST API**: Provides endpoints for price prediction via HTTP POST requests
- **Technical Indicators**: Incorporates features like moving averages, volatility, RSI, MACD, and Bollinger Bands
- **CORS Support**: Configured for frontend integration (e.g., React apps on localhost:3000)
- **Django REST Framework**: Built with DRF for robust API development
- **SQLite Database**: Lightweight database for development and testing

## Prerequisites

- Python 3.8 or higher
- Django 4.2.7
- Required Python packages (see Installation)

## Installation

1. **Clone the repository** (if applicable) or navigate to the project directory:
   ```
   cd gold_price_app
   ```

2. **Create a virtual environment**:
   ```
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - On Windows: `venv\Scripts\activate`
   - On macOS/Linux: `source venv/bin/activate`

4. **Install dependencies**:
   ```
   pip install django djangorestframework django-cors-headers scikit-learn joblib numpy pandas
   ```

5. **Run migrations** (if needed):
   ```
   python manage.py migrate
   ```

6. **Start the development server**:
   ```
   python manage.py runserver
   ```

The app will be available at `http://127.0.0.1:8000/`

## Usage

### Training the Model

Before using the prediction API, ensure the model is trained:

1. Place the training dataset (`gold_price_forecasting_dataset.csv`) in the parent directory (`../`)
2. Run the training script:
   ```
   python train_model.py
   ```

This will generate `model.pkl` and `scaler.pkl` files in the project root.

### Making Predictions

Send a POST request to the `/predict/` endpoint with JSON data containing the required features:

**Endpoint**: `POST /predict/`

**Request Body** (JSON):
```json
{
  "open": 1950.50,
  "high": 1965.20,
  "low": 1945.80,
  "close": 1960.10,
  "volume": 150000,
  "ma_7": 1955.25,
  "ma_30": 1948.75,
  "ma_90": 1935.60,
  "volatility_7": 12.5,
  "volatility_30": 15.8,
  "rsi": 65.4,
  "macd": 8.5,
  "macd_signal": 7.2,
  "bb_upper": 1975.30,
  "bb_lower": 1925.40
}
```

**Response** (JSON):
```json
{
  "predicted_price": 1968.45
}
```

### Error Handling

The API returns appropriate error messages for:
- Missing model/scaler files
- Invalid or missing input fields
- Internal server errors

## API Endpoints

- `POST /predict/`: Predict gold price based on input features

## Project Structure

```
gold_price_app/
├── gold_price_app/          # Main Django project
│   ├── settings.py         # Django settings
│   ├── urls.py             # URL configuration
│   ├── views.py            # Main views (if any)
│   └── ...
├── predictor/              # Prediction app
│   ├── views.py            # API views for prediction
│   ├── models.py           # Django models (if any)
│   ├── urls.py             # App URL configuration
│   └── ...
├── templates/              # HTML templates
├── model.pkl               # Trained ML model
├── scaler.pkl              # Feature scaler
├── train_model.py          # Model training script
├── manage.py               # Django management script
└── README.md               # This file
```

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes and commit: `git commit -am 'Add feature'`
4. Push to the branch: `git push origin feature-name`
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.


