"""
Prediction Module
Make predictions on new data
"""

import pandas as pd
import numpy as np
import yaml
import joblib


def load_config():
    """Load configuration from YAML file"""
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model_and_scaler():
    """Load trained model and scaler"""
    model = joblib.load('models/model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    print("✅ Model and scaler loaded")
    return model, scaler


def preprocess_input(data, scaler):
    """
    Preprocess input data for prediction
    
    Args:
        data: dict with keys: education, age, BMI, currentSmoker, heartRate
        scaler: fitted StandardScaler
    
    Returns:
        Preprocessed feature array
    """
    # Create features
    features = {}
    
    # Basic features
    features['education'] = data['education']
    features['age'] = data['age']
    features['BMI'] = data['BMI']
    features['is_smoker'] = 1 if data['currentSmoker'] == 1 else 0
    features['heartRate'] = data['heartRate']
    
    # BMI category
    bmi = data['BMI']
    if bmi < 18.5:
        features['BMI_category'] = 0
    elif 18.5 <= bmi < 25:
        features['BMI_category'] = 1
    elif 25 <= bmi < 30:
        features['BMI_category'] = 2
    else:
        features['BMI_category'] = 3
    
    # Age group
    age = data['age']
    if age <= 35:
        features['age_group'] = 0
    elif age <= 45:
        features['age_group'] = 1
    elif age <= 55:
        features['age_group'] = 2
    else:
        features['age_group'] = 3
    
    # Interaction features
    features['BMI_age_interaction'] = data['BMI'] * data['age']
    features['heart_bmi_risk'] = int(data['heartRate'] > 80) * int(data['BMI'] > 25)
    
    # Risk score
    risk_score = 0
    risk_score += int(age > 50) * 2
    risk_score += int(bmi > 25) * 2
    risk_score += int(data['currentSmoker'] == 1) * 3
    risk_score += int(data['heartRate'] > 80) * 1
    features['risk_score'] = risk_score
    
    # Create DataFrame
    df = pd.DataFrame([features])
    
    # Scale numerical features
    numerical_features = ['age', 'BMI', 'heartRate', 'BMI_age_interaction', 'risk_score']
    df[numerical_features] = scaler.transform(df[numerical_features])
    
    # Ensure correct column order
    feature_order = [
        'education', 'age', 'BMI', 'is_smoker', 'heartRate',
        'BMI_category', 'age_group', 'BMI_age_interaction',
        'heart_bmi_risk', 'risk_score'
    ]
    
    return df[feature_order]


def predict(model, scaler, input_data):
    """
    Make prediction
    
    Args:
        model: trained model
        scaler: fitted scaler
        input_data: dict with patient data
    
    Returns:
        prediction and risk level
    """
    # Preprocess
    X = preprocess_input(input_data, scaler)
    
    # Predict
    prediction = model.predict(X)[0]
    prediction = np.clip(prediction, 0, 1)
    
    # Determine risk level
    if prediction < 0.3:
        risk_level = "Low Risk"
    elif prediction < 0.6:
        risk_level = "Moderate Risk"
    else:
        risk_level = "High Risk"
    
    return prediction, risk_level


def main():
    """Main execution function for testing"""
    print("=" * 60)
    print("PREDICTION MODULE TEST")
    print("=" * 60)
    
    # Load model and scaler
    model, scaler = load_model_and_scaler()
    
    # Example input
    sample_input = {
        'education': 3,
        'age': 45,
        'BMI': 28.5,
        'currentSmoker': 1,
        'heartRate': 85
    }
    
    print("\n📋 Sample Input:")
    for key, value in sample_input.items():
        print(f"   {key}: {value}")
    
    # Make prediction
    prediction, risk_level = predict(model, scaler, sample_input)
    
    print("\n🔮 Prediction Results:")
    print(f"   Hypertension Risk Score: {prediction:.4f}")
    print(f"   Risk Level: {risk_level}")
    print(f"   Probability: {prediction*100:.2f}%")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
