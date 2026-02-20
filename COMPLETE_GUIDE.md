# 📘 Complete Guide - BP Prediction MLOps Project

## 🎯 Project Overview

This is a complete end-to-end Machine Learning Operations (MLOps) project for predicting hypertension risk based on health metrics. The project demonstrates industry-standard ML pipeline practices with full automation, tracking, and deployment capabilities.

---

## 📊 Dataset Information

**Source**: [Kaggle - Hypertension Data](https://www.kaggle.com/datasets/aanya08/hypertension-data?resource=download)

**Features**:
- `education`: Education level (1-4)
- `age`: Patient age (years)
- `BMI`: Body Mass Index
- `currentSmoker`: Smoking status (1=Yes, 2=No)
- `heartRate`: Heart rate (bpm)
- `prevalentHyp`: Target variable (0=No, 1=Yes)

**Size**: ~4,000+ records

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     DATA PIPELINE                            │
├─────────────────────────────────────────────────────────────┤
│  Raw Data → Cleaning → Feature Engineering → Train/Test     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   MODEL TRAINING                             │
├─────────────────────────────────────────────────────────────┤
│  Ridge Regression │ Lasso Regression │ Random Forest        │
│                   (MLflow Tracking)                          │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   EVALUATION & MONITORING                    │
├─────────────────────────────────────────────────────────────┤
│  Metrics │ Visualizations │ Drift Detection                 │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   DEPLOYMENT                                 │
├─────────────────────────────────────────────────────────────┤
│  FastAPI REST API │ Docker Container                        │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure Explained

```
BPPredictionRegression/
│
├── data/                          # Data storage
│   ├── raw/                       # Original dataset
│   │   └── Hypertension_data.csv
│   └── processed/                 # Cleaned & split data
│       ├── processed_data.csv
│       ├── train.csv
│       └── test.csv
│
├── src/                           # Source code
│   ├── data_ingest.py            # Stage 1: Load data
│   ├── data_cleaning.py          # Stage 2: Clean data
│   ├── feature_engineering.py    # Stage 3: Create features
│   ├── train.py                  # Stage 4: Train models
│   ├── evaluate.py               # Stage 5: Evaluate models
│   └── predict.py                # Inference module
│
├── configs/                       # Configuration
│   └── config.yaml               # All parameters
│
├── notebooks/                     # Analysis notebooks
│   └── 01_eda.ipynb              # Exploratory Data Analysis
│
├── models/                        # Saved models
│   ├── model.pkl                 # Best trained model
│   └── scaler.pkl                # Feature scaler
│
├── reports/                       # Generated reports
│   ├── eda_report.html           # Auto-EDA report
│   ├── metrics.json              # Model metrics
│   ├── predictions_plot.png      # Visualizations
│   ├── residuals_plot.png
│   ├── confusion_matrix.png
│   └── drift_report.html         # Drift analysis
│
├── mlruns/                        # MLflow tracking
│   └── [experiment_data]
│
├── api/                           # REST API
│   └── main.py                   # FastAPI application
│
├── monitoring/                    # Monitoring tools
│   └── drift_check.py            # Data drift detection
│
├── docker/                        # Containerization
│   └── Dockerfile                # Docker configuration
│
├── run_pipeline.py               # Complete pipeline runner
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── QUICKSTART.md                 # Quick start guide
├── MLFLOW_GUIDE.md              # MLflow tutorial
├── COMPLETE_GUIDE.md            # This file
└── .gitignore                    # Git ignore rules
```

---

## 🔄 Pipeline Stages Detailed

### Stage 1: Data Ingestion (`src/data_ingest.py`)

**Purpose**: Load and validate raw data

**Operations**:
- Load CSV file
- Check data shape and types
- Validate column names
- Create directory structure
- Save to raw data folder

**Output**: `data/raw/Hypertension_data.csv`

**Run**: `python src/data_ingest.py`

---

### Stage 2: Data Cleaning (`src/data_cleaning.py`)

**Purpose**: Clean and prepare data

**Operations**:
- Handle missing values (median/mode imputation)
- Remove duplicates
- Detect and cap outliers (IQR method)
- Validate data types
- Generate cleaning report

**Output**: `data/processed/processed_data.csv`

**Run**: `python src/data_cleaning.py`

**Key Functions**:
```python
- check_missing_values()    # Identify missing data
- handle_missing_values()   # Impute missing values
- remove_duplicates()       # Remove duplicate rows
- handle_outliers()         # Cap outliers using IQR
- validate_data_types()     # Ensure correct types
```

---

### Stage 3: Feature Engineering (`src/feature_engineering.py`)

**Purpose**: Create and transform features

**Operations**:
- Create BMI categories (underweight, normal, overweight, obese)
- Create age groups (4 categories)
- Generate interaction features (BMI × Age)
- Calculate risk scores
- Encode categorical variables
- Scale numerical features (StandardScaler)
- Split into train/test sets (80/20)

**Output**: 
- `data/processed/train.csv`
- `data/processed/test.csv`
- `models/scaler.pkl`

**Run**: `python src/feature_engineering.py`

**New Features Created**:
```python
1. BMI_category        # 0=Underweight, 1=Normal, 2=Overweight, 3=Obese
2. age_group           # 0-3 based on age ranges
3. BMI_age_interaction # BMI * Age
4. heart_bmi_risk      # Combined heart rate and BMI risk
5. risk_score          # Composite risk score (0-8)
6. is_smoker           # Binary smoking indicator
```

---

### Stage 4: Model Training (`src/train.py`)

**Purpose**: Train multiple models with MLflow tracking

**Models Trained**:
1. **Ridge Regression** (L2 regularization)
2. **Lasso Regression** (L1 regularization)
3. **Random Forest Regressor** (ensemble method)

**Operations**:
- Setup MLflow experiment
- Train each model
- Perform 5-fold cross-validation
- Log parameters, metrics, and models
- Select best model based on CV MAE
- Save best model

**Output**: 
- `models/model.pkl`
- `mlruns/` (MLflow tracking data)

**Run**: `python src/train.py`

**Metrics Tracked**:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score
- CV MAE (Cross-validation MAE)

**MLflow Logging**:
```python
# Parameters
- model_type, alpha, n_estimators, max_depth, etc.

# Metrics
- train_mae, train_rmse, train_r2, cv_mae

# Artifacts
- Trained model (serialized)
```

---

### Stage 5: Model Evaluation (`src/evaluate.py`)

**Purpose**: Evaluate model on test data

**Operations**:
- Load test data and trained model
- Make predictions
- Calculate regression metrics (MAE, RMSE, R²)
- Calculate classification metrics (Accuracy, Precision, Recall, F1, AUC)
- Generate visualizations
- Save metrics and plots

**Output**:
- `reports/metrics.json`
- `reports/predictions_plot.png`
- `reports/residuals_plot.png`
- `reports/confusion_matrix.png`

**Run**: `python src/evaluate.py`

**Visualizations**:
1. Actual vs Predicted scatter plot
2. Residual plot
3. Residual distribution
4. Confusion matrix heatmap

---

### Stage 6: Drift Detection (`monitoring/drift_check.py`)

**Purpose**: Monitor data drift over time

**Operations**:
- Compare reference (train) vs current (test) data
- Detect feature drift using statistical tests
- Generate drift report with Evidently
- Calculate drift metrics
- Save drift summary

**Output**:
- `reports/drift_report.html`
- `reports/drift_tests.html`
- `reports/drift_summary.json`

**Run**: `python monitoring/drift_check.py`

**Drift Detection Methods**:
- Statistical tests (Kolmogorov-Smirnov, Chi-squared)
- Distribution comparison
- Feature-wise drift analysis

---

## 🚀 Running the Project

### Option 1: Complete Pipeline (Recommended)

```bash
# Run all stages automatically
python run_pipeline.py
```

This executes all 6 stages in sequence and provides a summary.

### Option 2: Individual Stages

```bash
# Run stages one by one
python src/data_ingest.py
python src/data_cleaning.py
python src/feature_engineering.py
python src/train.py
python src/evaluate.py
python monitoring/drift_check.py
```

### Option 3: Jupyter Notebook

```bash
# For exploratory analysis
jupyter notebook notebooks/01_eda.ipynb
```

---

## 📊 MLflow Usage

### Start MLflow UI
```bash
mlflow ui
```
Access at: `http://localhost:5000`

### What You'll See:
1. **Experiments**: BP_Prediction_Experiment
2. **Runs**: 3 runs (Ridge, Lasso, RandomForest)
3. **Metrics**: MAE, RMSE, R², CV MAE for each run
4. **Parameters**: Model hyperparameters
5. **Artifacts**: Saved models

### Compare Models:
1. Select multiple runs (checkboxes)
2. Click "Compare" button
3. View side-by-side comparison
4. Identify best performing model

### Load Model from MLflow:
```python
import mlflow

# Load specific run
model = mlflow.sklearn.load_model("runs:/<run_id>/model")

# Or load from registry
model = mlflow.pyfunc.load_model("models:/BP_Prediction_Model/Production")
```

---

## 🌐 API Deployment

### Start API Server
```bash
cd api
uvicorn main:app --reload
```

Access at: `http://localhost:8000`

### API Endpoints:

#### 1. Root
```bash
GET http://localhost:8000/
```

#### 2. Health Check
```bash
GET http://localhost:8000/health
```

#### 3. Model Info
```bash
GET http://localhost:8000/model-info
```

#### 4. Predict (Single)
```bash
POST http://localhost:8000/predict
Content-Type: application/json

{
  "education": 3,
  "age": 45,
  "BMI": 28.5,
  "currentSmoker": 1,
  "heartRate": 85
}
```

**Response**:
```json
{
  "risk_score": 0.6234,
  "risk_level": "Moderate Risk",
  "probability_percentage": 62.34,
  "recommendation": "Monitor blood pressure regularly..."
}
```

#### 5. Batch Predict
```bash
POST http://localhost:8000/batch-predict
Content-Type: application/json

[
  {"education": 3, "age": 45, "BMI": 28.5, "currentSmoker": 1, "heartRate": 85},
  {"education": 2, "age": 35, "BMI": 22.0, "currentSmoker": 2, "heartRate": 70}
]
```

### Interactive API Docs
Visit: `http://localhost:8000/docs` for Swagger UI

---

## 🐳 Docker Deployment

### Build Image
```bash
cd docker
docker build -t bp-prediction:latest .
```

### Run Container
```bash
docker run -d -p 8000:8000 --name bp-api bp-prediction:latest
```

### Test Container
```bash
curl http://localhost:8000/health
```

### Stop Container
```bash
docker stop bp-api
docker rm bp-api
```

---

## 📈 Model Performance

### Expected Metrics:
- **MAE**: 0.15 - 0.25 (lower is better)
- **RMSE**: 0.20 - 0.35 (lower is better)
- **R²**: 0.60 - 0.80 (higher is better)
- **Accuracy**: 75% - 85%
- **AUC-ROC**: 0.70 - 0.85

### Interpretation:
- **Low Risk** (< 0.3): Maintain healthy lifestyle
- **Moderate Risk** (0.3 - 0.6): Monitor regularly
- **High Risk** (> 0.6): Consult healthcare provider

---

## 🔧 Configuration

Edit `configs/config.yaml` to customize:

```yaml
# Data paths
data:
  raw_data: "data/raw/Hypertension_data.csv"
  
# Model parameters
model:
  test_size: 0.2
  random_state: 42
  ridge:
    alpha: 1.0
  lasso:
    alpha: 0.1
  random_forest:
    n_estimators: 100
    max_depth: 10
```

---

## 🎓 Learning Resources

### For Beginners:
1. Run `python run_pipeline.py`
2. Explore `reports/eda_report.html`
3. Check `reports/metrics.json`
4. View MLflow UI

### For Intermediate:
1. Modify `configs/config.yaml`
2. Experiment with hyperparameters
3. Add new features in `feature_engineering.py`
4. Try different models in `train.py`

### For Advanced:
1. Implement feature store (Feast)
2. Set up remote MLflow server
3. Add A/B testing
4. Deploy to cloud (AWS/Azure/GCP)
5. Set up CI/CD pipeline

---

## 🐛 Troubleshooting

### Common Issues:

#### 1. Import Errors
```bash
# Solution: Install dependencies
pip install -r requirements.txt
```

#### 2. File Not Found
```bash
# Solution: Run from project root
cd BPPredictionRegression
python src/train.py
```

#### 3. MLflow UI Not Starting
```bash
# Solution: Check port availability
mlflow ui --port 5001
```

#### 4. Model Not Loading
```bash
# Solution: Retrain model
python src/train.py
```

#### 5. API Errors
```bash
# Solution: Check model files exist
dir models
# Should see: model.pkl, scaler.pkl
```

---

## 📚 Additional Documentation

- **README.md**: Project overview and setup
- **QUICKSTART.md**: Fast 5-minute setup
- **MLFLOW_GUIDE.md**: Detailed MLflow tutorial
- **COMPLETE_GUIDE.md**: This comprehensive guide

---

## 🎯 Next Steps

### Immediate:
- [ ] Run complete pipeline
- [ ] Explore MLflow UI
- [ ] Test API endpoints
- [ ] Review EDA notebook

### Short-term:
- [ ] Tune hyperparameters
- [ ] Add more features
- [ ] Improve model performance
- [ ] Set up monitoring dashboard

### Long-term:
- [ ] Deploy to cloud
- [ ] Implement CI/CD
- [ ] Add feature store
- [ ] Set up automated retraining
- [ ] Build web interface

---

## 🤝 Contributing

To contribute:
1. Fork the repository
2. Create feature branch
3. Make changes
4. Test thoroughly
5. Submit pull request

---

## 📄 License

MIT License - Feel free to use for learning and projects

---

## 👤 Author

**Srinath**
- GitHub: [@SrinathMLOps](https://github.com/SrinathMLOps)
- Project: [BPPredictionRegression](https://github.com/SrinathMLOps/BPPredictionRegression)

---

## 🙏 Acknowledgments

- Dataset: [Kaggle - Hypertension Data](https://www.kaggle.com/datasets/aanya08/hypertension-data)
- MLflow: [mlflow.org](https://mlflow.org)
- FastAPI: [fastapi.tiangolo.com](https://fastapi.tiangolo.com)
- Evidently: [evidentlyai.com](https://evidentlyai.com)

---

**Happy Learning and Building! 🚀**
