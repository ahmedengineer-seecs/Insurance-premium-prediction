from fastapi import FastAPI
from fastapi.responses import JSONResponse
from model import predict
from schema import user_input
from schema.user_input import UserInput
from config.city_tier import tier_1_cities, tier_2_cities
from model.predict import model, Model_version, predict_output
import pandas as pd
from schema.predict_response import PredictionResponse

app = FastAPI()
from schema.user_input import UserInput

        
@app.get('/')
def home():
    return JSONResponse(status_code=200, content={'message': 'Welcome to the Insurance Premium Prediction API'})


@app.get('/health')
def health_check():
    return JSONResponse(status_code=200, content={'status': 'healthy', 'model_version': Model_version, 'model_loaded': model is not None})


@app.post('/predict', response_model=PredictionResponse)
def predict_premium(data: UserInput):
    user_input = pd.DataFrame([{
        'age': data.age,
        'bmi': data.bmi,
        'age_group': data.age_group,
        'lifestyle_risk': data.lifestyle_risk,
        'city_tier': data.city_tier,
        'income_lpa': data.income_lpa,
        'occupation': data.occupation
    }])
    try:
        prediction, confidence, class_probabilities = predict_output(user_input)
        return JSONResponse(status_code=200, content={
            'predicted_category': prediction,
            'confidence_score': confidence,
            'class_probabilities': class_probabilities
        })
    except Exception as e:
        return JSONResponse(status_code=500, content={'error': str(e)})