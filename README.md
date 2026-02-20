# BP Prediction Regression - End-to-End MLOps Project

## 🎯 Project Overview
This project predicts hypertension risk (prevalentHyp) using health metrics like age, BMI, smoking status, and heart rate. Built with complete MLOps pipeline including MLflow tracking, drift detection, and FastAPI deployment.

## 📊 Dataset
**Source**: [Kaggle - Hypertension Data](https://www.kaggle.com/datasets/aanya08/hypertension-data?resource=download)

**Features**:
- `education`: Education level
- `age`: Age of patient
- `BMI`: Body Mass Index
- `currentSmoker`: Smoking status (1=Yes, 2=No)
- `prevalentHyp`: Target variable (0=No Hypertension, 1=Hypertension)
- `heartRate`: Heart rate measurement

## 🏗️ Project Structure
```
BPPredictionRegression/
├── data/
│   ├── raw/                    # Original dataset
│   └── processed/              # Cleaned & engineered features
├── notebooks/
│   └── 01_eda.ipynb           # Exploratory Data Analysis
├── src/
│   ├── data_ingest.py         # Data loading
│   ├── data_cleaning.py       # Data preprocessing
│   ├── feature_engineering.py # Feature creation
│   ├── train.py               # Model training
│   ├── evaluate.py            # Model evaluation
│   └── predict.py             # Inference
├── configs/
│   └── config.yaml            # Configuration parameters
├── reports/
│   ├── eda_report.html        # Auto-EDA report
│   └── metrics.json           # Model metrics
├── models/
│   └── model.pkl              # Trained model
├── mlruns/                    # MLflow tracking
├── api/
│   └── main.py                # FastAPI deployment
├── monitoring/
│   └── drift_check.py         # Data drift detection
├── docker/
│   └── Dockerfile             # Container configuration
├── requirements.txt
└── README.md
```

## 🚀 Pipeline Stages

### Stage 1: Data Ingestion
- Load raw CSV data
- Initial data validation

### Stage 2: Data Cleaning
- Handle missing values
- Remove duplicates
- Fix data types
- Outlier detection

### Stage 3: Data Analysis
- Statistical summaries
- Correlation analysis
- Group-by insights

### Stage 4: EDA (Exploratory Data Analysis)
- Visualizations
- Auto-EDA with ydata-profiling
- Distribution analysis

### Stage 5: Feature Engineering
- Encoding categorical variables
- Scaling numerical features
- Creating interaction features
- BMI categories

### Stage 6: Model Building
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- Hyperparameter tuning

### Stage 7: Evaluation
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² Score
- Cross-validation

### Stage 8: Deployment
- FastAPI REST API
- Docker containerization
- Health check endpoints

### Stage 9: MLOps
- MLflow experiment tracking
- Model versioning
- Drift detection
- Performance monitoring

## 📦 Installation

```bash
# Clone repository
git clone https://github.com/SrinathMLOps/BPPredictionRegression.git
cd BPPredictionRegression

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 🔧 Usage

### 1. Run Complete Pipeline
```bash
python src/data_ingest.py
python src/data_cleaning.py
python src/feature_engineering.py
python src/train.py
python src/evaluate.py
```

### 2. MLflow Tracking
```bash
# Start MLflow UI
mlflow ui

# Access at http://localhost:5000
```

### 3. API Deployment
```bash
# Run FastAPI server
uvicorn api.main:app --reload

# Access at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 4. Docker Deployment
```bash
cd docker
docker build -t bp-prediction .
docker run -p 8000:8000 bp-prediction
```

### 5. Drift Detection
```bash
python monitoring/drift_check.py
```

## 📊 Model Performance
Results will be logged in `reports/metrics.json` and MLflow UI.

## 🔍 API Endpoints

- `POST /predict` - Get BP prediction
- `GET /health` - Health check
- `GET /model-info` - Model metadata

## 🛠️ Technologies Used
- **ML**: scikit-learn, pandas, numpy
- **Tracking**: MLflow
- **EDA**: ydata-profiling, matplotlib, seaborn
- **API**: FastAPI, uvicorn
- **Monitoring**: evidently
- **Containerization**: Docker

## 📈 Future Enhancements
- [ ] Feature Store integration (Feast)
- [ ] Real-time predictions
- [ ] A/B testing framework
- [ ] Advanced drift detection
- [ ] Model retraining pipeline

## 👤 Author
**Srinath**
- GitHub: [@SrinathMLOps](https://github.com/SrinathMLOps)

## 📄 License
MIT License
