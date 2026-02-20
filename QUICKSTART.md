# 🚀 Quick Start Guide - BP Prediction Project

## ⚡ Fast Setup (5 minutes)

### 1. Clone & Setup
```bash
# Clone repository
git clone https://github.com/SrinathMLOps/BPPredictionRegression.git
cd BPPredictionRegression

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Complete Pipeline
```bash
# Run all stages automatically
python run_pipeline.py
```

This will execute:
- ✅ Data Ingestion
- ✅ Data Cleaning  
- ✅ Feature Engineering
- ✅ Model Training (Ridge, Lasso, RandomForest)
- ✅ Model Evaluation
- ✅ Drift Detection

**Time**: ~2-3 minutes

### 3. View Results

#### MLflow UI (Model Tracking)
```bash
mlflow ui
```
Open: `http://localhost:5000`

#### Reports
- EDA Report: `reports/eda_report.html`
- Metrics: `reports/metrics.json`
- Plots: `reports/*.png`
- Drift Report: `reports/drift_report.html`

### 4. Test API
```bash
# Start API server
cd api
uvicorn main:app --reload
```
Open: `http://localhost:8000/docs`

#### Test Prediction
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "education": 3,
    "age": 45,
    "BMI": 28.5,
    "currentSmoker": 1,
    "heartRate": 85
  }'
```

### 5. Explore EDA Notebook
```bash
jupyter notebook notebooks/01_eda.ipynb
```

---

## 📋 Manual Step-by-Step

If you prefer to run stages individually:

```bash
# Stage 1: Data Ingestion
python src/data_ingest.py

# Stage 2: Data Cleaning
python src/data_cleaning.py

# Stage 3: Feature Engineering
python src/feature_engineering.py

# Stage 4: Model Training
python src/train.py

# Stage 5: Model Evaluation
python src/evaluate.py

# Stage 6: Drift Detection
python monitoring/drift_check.py

# Stage 7: Test Prediction
python src/predict.py
```

---

## 🐳 Docker Deployment

```bash
# Build image
cd docker
docker build -t bp-prediction .

# Run container
docker run -p 8000:8000 bp-prediction

# Test
curl http://localhost:8000/health
```

---

## 📊 Project Outputs

After running the pipeline, you'll have:

### Models
- `models/model.pkl` - Best trained model
- `models/scaler.pkl` - Feature scaler

### Data
- `data/raw/Hypertension_data.csv` - Original data
- `data/processed/processed_data.csv` - Cleaned data
- `data/processed/train.csv` - Training set
- `data/processed/test.csv` - Test set

### Reports
- `reports/eda_report.html` - Comprehensive EDA
- `reports/metrics.json` - Model performance
- `reports/predictions_plot.png` - Actual vs Predicted
- `reports/residuals_plot.png` - Residual analysis
- `reports/confusion_matrix.png` - Classification results
- `reports/drift_report.html` - Data drift analysis

### MLflow
- `mlruns/` - Experiment tracking data

---

## 🎯 Common Tasks

### View Model Performance
```bash
# Check metrics
cat reports/metrics.json

# Or use Python
python -c "import json; print(json.load(open('reports/metrics.json', 'r')))"
```

### Compare Models in MLflow
```bash
mlflow ui
# Navigate to experiment
# Select multiple runs
# Click "Compare"
```

### Make Predictions
```python
from src.predict import load_model_and_scaler, predict

model, scaler = load_model_and_scaler()

input_data = {
    'education': 3,
    'age': 45,
    'BMI': 28.5,
    'currentSmoker': 1,
    'heartRate': 85
}

prediction, risk_level = predict(model, scaler, input_data)
print(f"Risk Score: {prediction:.4f}")
print(f"Risk Level: {risk_level}")
```

### Check Drift
```bash
python monitoring/drift_check.py
# View: reports/drift_report.html
```

---

## 🔧 Troubleshooting

### Issue: Module not found
```bash
# Ensure virtual environment is activated
# Reinstall dependencies
pip install -r requirements.txt
```

### Issue: MLflow UI not starting
```bash
# Try different port
mlflow ui --port 5001
```

### Issue: API not working
```bash
# Check if models exist
dir models

# Retrain if needed
python src/train.py
```

### Issue: Permission denied
```bash
# Windows: Run as administrator
# Linux/Mac: Check file permissions
chmod +x run_pipeline.py
```

---

## 📚 Next Steps

1. ✅ Run pipeline
2. ✅ Explore MLflow UI
3. ✅ Test API endpoints
4. ✅ Review EDA notebook
5. ⬜ Customize features
6. ⬜ Tune hyperparameters
7. ⬜ Deploy to cloud
8. ⬜ Set up CI/CD

---

## 💡 Tips

- **First time?** Run `python run_pipeline.py` for complete setup
- **Experimenting?** Modify `configs/config.yaml` for parameters
- **Production?** Use Docker deployment
- **Monitoring?** Check drift reports regularly
- **Learning?** Read `MLFLOW_GUIDE.md` for MLflow details

---

## 🆘 Need Help?

- Check `README.md` for detailed documentation
- Read `MLFLOW_GUIDE.md` for MLflow usage
- Review code comments in `src/` files
- Open an issue on GitHub

---

**Happy Predicting! 🎉**
