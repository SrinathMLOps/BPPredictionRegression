"""
FastAPI Application for BP Prediction
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
from typing import Dict
import sys
sys.path.append('..')
from src.predict import preprocess_input


# Initialize FastAPI app
app = FastAPI(
    title="BP Prediction API",
    description="Hypertension Risk Prediction API",
    version="1.0.0"
)

# Load model and scaler at startup
model = None
scaler = None


@app.on_event("startup")
async def load_model():
    """Load model and scaler on startup"""
    global model, scaler
    try:
        model = joblib.load('../models/model.pkl')
        scaler = joblib.load('../models/scaler.pkl')
        print("✅ Model and scaler loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")


# Request model
class PredictionRequest(BaseModel):
    education: int = Field(..., ge=1, le=4, description="Education level (1-4)")
    age: int = Field(..., ge=18, le=100, description="Age in years")
    BMI: float = Field(..., ge=10, le=60, description="Body Mass Index")
    currentSmoker: int = Field(..., ge=1, le=2, description="Smoking status (1=Yes, 2=No)")
    heartRate: int = Field(..., ge=40, le=200, description="Heart rate (bpm)")
    
    class Config:
        schema_extra = {
            "example": {
                "education": 3,
                "age": 45,
                "BMI": 28.5,
                "currentSmoker": 1,
                "heartRate": 85
            }
        }


# Response model
class PredictionResponse(BaseModel):
    risk_score: float
    risk_level: str
    probability_percentage: float
    recommendation: str


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "BP Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "health": "/health",
            "model_info": "/model-info"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    }


@app.get("/model-info")
async def model_info():
    """Get model information"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "features": [
            "education", "age", "BMI", "is_smoker", "heartRate",
            "BMI_category", "age_group", "BMI_age_interaction",
            "heart_bmi_risk", "risk_score"
        ],
        "target": "prevalentHyp"
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make hypertension risk prediction
    
    Args:
        request: PredictionRequest with patient data
    
    Returns:
        PredictionResponse with risk score and recommendations
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert request to dict
        input_data = request.dict()
        
        # Preprocess
        X = preprocess_input(input_data, scaler)
        
        # Predict
        prediction = model.predict(X)[0]
        prediction = np.clip(prediction, 0, 1)
        
        # Determine risk level
        if prediction < 0.3:
            risk_level = "Low Risk"
            recommendation = "Maintain healthy lifestyle. Regular checkups recommended."
        elif prediction < 0.6:
            risk_level = "Moderate Risk"
            recommendation = "Monitor blood pressure regularly. Consider lifestyle modifications."
        else:
            risk_level = "High Risk"
            recommendation = "Consult healthcare provider immediately. Lifestyle changes and medication may be needed."
        
        return PredictionResponse(
            risk_score=float(prediction),
            risk_level=risk_level,
            probability_percentage=float(prediction * 100),
            recommendation=recommendation
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/batch-predict")
async def batch_predict(requests: list[PredictionRequest]):
    """
    Make batch predictions
    
    Args:
        requests: List of PredictionRequest objects
    
    Returns:
        List of predictions
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = []
        for req in requests:
            input_data = req.dict()
            X = preprocess_input(input_data, scaler)
            prediction = model.predict(X)[0]
            prediction = np.clip(prediction, 0, 1)
            
            if prediction < 0.3:
                risk_level = "Low Risk"
            elif prediction < 0.6:
                risk_level = "Moderate Risk"
            else:
                risk_level = "High Risk"
            
            results.append({
                "input": input_data,
                "risk_score": float(prediction),
                "risk_level": risk_level,
                "probability_percentage": float(prediction * 100)
            })
        
        return {"predictions": results, "count": len(results)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
