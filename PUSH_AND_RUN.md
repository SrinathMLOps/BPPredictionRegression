# 🚀 How to Push to GitHub and Run the Project

## 📤 Step 1: Push to GitHub

Your repository is already initialized and committed. Now push it:

```bash
# Push to GitHub (you may need to authenticate)
git push -u origin main
```

If you encounter authentication issues:

### Option A: Using Personal Access Token (Recommended)
1. Go to GitHub.com → Settings → Developer settings → Personal access tokens
2. Generate new token (classic) with `repo` scope
3. Copy the token
4. When prompted for password, paste the token

### Option B: Using GitHub CLI
```bash
# Install GitHub CLI first, then:
gh auth login
git push -u origin main
```

### Option C: Using SSH
```bash
# If you have SSH key set up:
git remote set-url origin git@github.com:SrinathMLOps/BPPredictionRegression.git
git push -u origin main
```

---

## 🏃 Step 2: Run the Project

### Quick Start (5 minutes)

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run complete pipeline
python run_pipeline.py
```

This will execute all stages:
- ✅ Data Ingestion
- ✅ Data Cleaning
- ✅ Feature Engineering
- ✅ Model Training (with MLflow)
- ✅ Model Evaluation
- ✅ Drift Detection

**Expected time**: 2-3 minutes

---

## 📊 Step 3: View Results

### A. MLflow UI (Model Tracking)
```bash
mlflow ui
```
Open browser: `http://localhost:5000`

You'll see:
- 3 model runs (Ridge, Lasso, RandomForest)
- Metrics comparison
- Best model selection
- Model artifacts

### B. Reports
Check the `reports/` folder:
- `eda_report.html` - Comprehensive data analysis
- `metrics.json` - Model performance metrics
- `predictions_plot.png` - Actual vs Predicted
- `residuals_plot.png` - Residual analysis
- `confusion_matrix.png` - Classification results
- `drift_report.html` - Data drift analysis

### C. Models
Check the `models/` folder:
- `model.pkl` - Best trained model
- `scaler.pkl` - Feature scaler

---

## 🌐 Step 4: Test the API

### Start API Server
```bash
# From project root
cd api
uvicorn main:app --reload
```

### Access API
- **Swagger UI**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`
- **Model Info**: `http://localhost:8000/model-info`

### Test Prediction
```bash
curl -X POST "http://localhost:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"education\": 3, \"age\": 45, \"BMI\": 28.5, \"currentSmoker\": 1, \"heartRate\": 85}"
```

Or use the interactive Swagger UI at `http://localhost:8000/docs`

---

## 📓 Step 5: Explore EDA Notebook

```bash
# Start Jupyter
jupyter notebook

# Open: notebooks/01_eda.ipynb
```

This notebook contains:
- Data exploration
- Visualizations
- Statistical analysis
- Auto-EDA report generation

---

## 🐳 Step 6: Docker Deployment (Optional)

### Build Docker Image
```bash
cd docker
docker build -t bp-prediction:latest .
```

### Run Container
```bash
docker run -d -p 8000:8000 --name bp-api bp-prediction:latest
```

### Test
```bash
curl http://localhost:8000/health
```

---

## 📋 Project Structure Overview

```
BPPredictionRegression/
├── data/
│   ├── raw/                    # Original dataset
│   └── processed/              # Cleaned data
├── src/                        # Source code (6 modules)
├── models/                     # Trained models
├── reports/                    # Generated reports
├── mlruns/                     # MLflow tracking
├── api/                        # FastAPI application
├── monitoring/                 # Drift detection
├── docker/                     # Docker configuration
├── notebooks/                  # Jupyter notebooks
├── configs/                    # Configuration files
├── run_pipeline.py            # Complete pipeline runner
└── requirements.txt           # Dependencies
```

---

## 🎯 What Each File Does

### Source Files (`src/`)
1. **data_ingest.py** - Loads raw data
2. **data_cleaning.py** - Cleans and validates data
3. **feature_engineering.py** - Creates features and splits data
4. **train.py** - Trains models with MLflow tracking
5. **evaluate.py** - Evaluates model performance
6. **predict.py** - Makes predictions on new data

### Configuration
- **configs/config.yaml** - All parameters and settings

### API
- **api/main.py** - FastAPI REST API for predictions

### Monitoring
- **monitoring/drift_check.py** - Detects data drift

### Documentation
- **README.md** - Project overview
- **QUICKSTART.md** - 5-minute setup guide
- **MLFLOW_GUIDE.md** - MLflow tutorial
- **COMPLETE_GUIDE.md** - Comprehensive documentation
- **PUSH_AND_RUN.md** - This file

---

## 🔧 Customization

### Change Model Parameters
Edit `configs/config.yaml`:
```yaml
model:
  ridge:
    alpha: 1.0  # Change this
  random_forest:
    n_estimators: 100  # Change this
    max_depth: 10      # Change this
```

### Add New Features
Edit `src/feature_engineering.py`:
```python
def create_new_feature(df):
    df['new_feature'] = df['age'] * df['BMI']
    return df
```

### Try Different Models
Edit `src/train.py`:
```python
from sklearn.ensemble import GradientBoostingRegressor

def train_gradient_boosting(X_train, y_train, config):
    model = GradientBoostingRegressor()
    # ... training code
```

---

## 📊 Expected Results

After running the pipeline, you should see:

### Model Performance
- **MAE**: ~0.15-0.25
- **RMSE**: ~0.20-0.35
- **R² Score**: ~0.60-0.80
- **Accuracy**: ~75-85%

### Files Generated
- 2 CSV files in `data/processed/`
- 2 model files in `models/`
- 6+ report files in `reports/`
- MLflow tracking data in `mlruns/`

---

## 🐛 Common Issues & Solutions

### Issue 1: Module not found
```bash
# Solution
pip install -r requirements.txt
```

### Issue 2: Permission denied
```bash
# Windows: Run as administrator
# Linux/Mac: Use sudo or check permissions
```

### Issue 3: Port already in use
```bash
# For MLflow
mlflow ui --port 5001

# For API
uvicorn api.main:app --port 8001
```

### Issue 4: Git push fails
```bash
# Check remote
git remote -v

# Re-add remote if needed
git remote remove origin
git remote add origin https://github.com/SrinathMLOps/BPPredictionRegression.git
git push -u origin main
```

---

## 📚 Learning Path

### Day 1: Setup & Run
- [ ] Push to GitHub
- [ ] Install dependencies
- [ ] Run pipeline
- [ ] View results

### Day 2: Understand
- [ ] Read COMPLETE_GUIDE.md
- [ ] Explore source code
- [ ] Check MLflow UI
- [ ] Review reports

### Day 3: Experiment
- [ ] Modify config.yaml
- [ ] Add new features
- [ ] Try different models
- [ ] Compare results

### Day 4: Deploy
- [ ] Test API locally
- [ ] Build Docker image
- [ ] Deploy container
- [ ] Test endpoints

### Day 5: Extend
- [ ] Add more models
- [ ] Improve features
- [ ] Set up monitoring
- [ ] Document changes

---

## 🎓 Next Steps

### Immediate (Today)
1. Push to GitHub
2. Run pipeline
3. View MLflow UI
4. Test API

### This Week
1. Understand each module
2. Experiment with parameters
3. Add custom features
4. Deploy with Docker

### This Month
1. Improve model performance
2. Add more visualizations
3. Set up CI/CD
4. Deploy to cloud

---

## 💡 Pro Tips

1. **Always activate virtual environment** before running
2. **Check MLflow UI** to compare model performance
3. **Read the logs** - they contain useful information
4. **Start with run_pipeline.py** - it runs everything
5. **Use config.yaml** - don't hardcode parameters
6. **Check reports/** - all outputs are saved there
7. **Test API with Swagger UI** - it's interactive
8. **Read MLFLOW_GUIDE.md** - understand tracking

---

## 🆘 Need Help?

### Documentation
- **Quick Start**: Read QUICKSTART.md
- **Complete Guide**: Read COMPLETE_GUIDE.md
- **MLflow Help**: Read MLFLOW_GUIDE.md

### Code Issues
- Check error messages carefully
- Review relevant source file
- Check config.yaml settings

### GitHub Issues
- Open issue on repository
- Provide error details
- Include steps to reproduce

---

## ✅ Verification Checklist

Before considering the project complete:

- [ ] Code pushed to GitHub
- [ ] Virtual environment created
- [ ] Dependencies installed
- [ ] Pipeline runs successfully
- [ ] MLflow UI accessible
- [ ] Reports generated
- [ ] Models saved
- [ ] API works
- [ ] Documentation read

---

## 🎉 Success Indicators

You'll know everything works when:

1. ✅ `python run_pipeline.py` completes without errors
2. ✅ `mlflow ui` shows 3 model runs
3. ✅ `reports/` folder has 6+ files
4. ✅ `models/` folder has 2 .pkl files
5. ✅ API returns predictions at `/predict`
6. ✅ All tests pass

---

## 📞 Support

If you encounter issues:

1. Check error message
2. Review relevant documentation
3. Check GitHub issues
4. Open new issue with details

---

**You're all set! Happy coding! 🚀**

---

## Quick Command Reference

```bash
# Push to GitHub
git push -u origin main

# Run pipeline
python run_pipeline.py

# Start MLflow
mlflow ui

# Start API
cd api && uvicorn main:app --reload

# Run Jupyter
jupyter notebook

# Build Docker
cd docker && docker build -t bp-prediction .

# Run Docker
docker run -p 8000:8000 bp-prediction
```

---

**Last Updated**: 2024
**Author**: Srinath
**Repository**: https://github.com/SrinathMLOps/BPPredictionRegression
