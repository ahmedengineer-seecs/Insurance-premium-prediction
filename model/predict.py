import pandas as pd
import pickle
import numpy as np

# import the ml model
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)
Model_version = '1.0.0'

def predict_output(user_input: pd.DataFrame):
    output = model.predict(user_input)[0]
    
    # Get probability scores
    probabilities = model.predict_proba(user_input)[0]
    confidence = float(np.max(probabilities))  # Highest probability as confidence
    
    # Get class labels and their probabilities
    classes = model.classes_
    class_probabilities = {str(classes[i]): float(probabilities[i]) for i in range(len(classes))}
    
    return output, confidence, class_probabilities