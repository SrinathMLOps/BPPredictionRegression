# MLflow Complete Guide for BP Prediction Project

## 🎯 What is MLflow?

MLflow is an open-source platform for managing the ML lifecycle, including:
- **Tracking**: Log parameters, metrics, and artifacts
- **Projects**: Package code in reusable format
- **Models**: Deploy models to various platforms
- **Registry**: Store and version models

## 📦 Installation

Already included in `requirements.txt`:
```bash
pip install mlflow==2.9.2
```

## 🚀 How MLflow is Integrated in This Project

### 1. Experiment Tracking (in `src/train.py`)

```python
import mlflow
import mlflow.sklearn

# Setup MLflow
mlflow.set_tracking_uri("mlruns")  # Local directory
mlflow.set_experiment("BP_Prediction_Experiment")

# Start a run
with mlflow.start_run(run_name="Ridge_Regression"):
    # Train model
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    
    # Log parameters
    mlflow.log_param("model_type", "Ridge")
    mlflow.log_param("alpha", 1.0)
    
    # Log metrics
    mlflow.log_metric("train_mae", mae)
    mlflow.log_metric("train_rmse", rmse)
    mlflow.log_metric("train_r2", r2)
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
```

### 2. What Gets Tracked?

For each model (Ridge, Lasso, Random Forest):
- **Parameters**: alpha, n_estimators, max_depth, etc.
- **Metrics**: MAE, RMSE, R², CV scores
- **Model**: Serialized model artifact
- **Metadata**: Timestamp, duration, user

## 📊 Using MLflow UI

### Start MLflow UI
```bash
# From project root directory
mlflow ui

# Or specify port
mlflow ui --port 5000
```

### Access the UI
Open browser: `http://localhost:5000`

### UI Features

#### 1. Experiments View
- See all experiments
- Compare runs side-by-side
- Filter and search runs

#### 2. Run Details
- Parameters used
- Metrics achieved
- Artifacts (models, plots)
- System info

#### 3. Compare Runs
- Select multiple runs
- Compare metrics in table/chart
- Identify best performing model

#### 4. Model Registry
- Register best models
- Version control
- Stage transitions (Staging → Production)

## 🔍 MLflow Directory Structure

After running training:
```
mlruns/
├── 0/                          # Default experiment
│   └── meta.yaml
├── 123456789/                  # Experiment ID
│   ├── meta.yaml
│   ├── abc123/                 # Run ID (Ridge)
│   │   ├── artifacts/
│   │   │   └── model/
│   │   ├── metrics/
│   │   │   ├── train_mae
│   │   │   ├── train_rmse
│   │   │   └── train_r2
│   │   ├── params/
│   │   │   ├── model_type
│   │   │   └── alpha
│   │   └── meta.yaml
│   ├── def456/                 # Run ID (Lasso)
│   └── ghi789/                 # Run ID (Random Forest)
```

## 📈 Viewing Experiment Results

### Command Line
```bash
# List experiments
mlflow experiments list

# Search runs
mlflow runs list --experiment-id 1

# Get run details
mlflow runs describe --run-id <run_id>
```

### Python API
```python
import mlflow

# Get experiment
experiment = mlflow.get_experiment_by_name("BP_Prediction_Experiment")

# Search runs
runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
print(runs[['metrics.train_mae', 'metrics.train_r2', 'params.model_type']])

# Get best run
best_run = runs.loc[runs['metrics.cv_mae'].idxmin()]
print(f"Best model: {best_run['params.model_type']}")
print(f"Best CV MAE: {best_run['metrics.cv_mae']}")
```

## 🎯 Step-by-Step Usage

### Step 1: Run Training
```bash
python src/train.py
```

This will:
- Create `mlruns/` directory
- Log 3 model runs (Ridge, Lasso, RandomForest)
- Save best model to `models/model.pkl`

### Step 2: Start MLflow UI
```bash
mlflow ui
```

### Step 3: Explore Results
1. Open `http://localhost:5000`
2. Click on "BP_Prediction_Experiment"
3. See all 3 runs with their metrics
4. Click on any run to see details

### Step 4: Compare Models
1. Select multiple runs (checkboxes)
2. Click "Compare"
3. View metrics side-by-side
4. See parameter differences

### Step 5: Register Best Model (Optional)
1. Click on best run
2. Scroll to "Artifacts"
3. Click "Register Model"
4. Create new model or add version

## 📊 Key Metrics to Monitor

### Regression Metrics
- **MAE** (Mean Absolute Error): Lower is better
- **RMSE** (Root Mean Squared Error): Lower is better
- **R²** (R-squared): Higher is better (0-1)
- **CV MAE**: Cross-validation MAE (most reliable)

### What to Look For
- Lowest CV MAE = Best model
- High R² (>0.7) = Good fit
- Similar train/test metrics = No overfitting

## 🔄 Model Versioning

### Register Model
```python
# In training script
mlflow.sklearn.log_model(
    model, 
    "model",
    registered_model_name="BP_Prediction_Model"
)
```

### Load Specific Version
```python
# Load latest version
model = mlflow.pyfunc.load_model("models:/BP_Prediction_Model/latest")

# Load specific version
model = mlflow.pyfunc.load_model("models:/BP_Prediction_Model/1")

# Load production model
model = mlflow.pyfunc.load_model("models:/BP_Prediction_Model/Production")
```

## 🎨 Advanced Features

### 1. Log Artifacts
```python
# Log plots
plt.savefig("feature_importance.png")
mlflow.log_artifact("feature_importance.png")

# Log files
mlflow.log_artifact("config.yaml")
```

### 2. Log Tags
```python
mlflow.set_tag("model_type", "regression")
mlflow.set_tag("dataset_version", "v1.0")
```

### 3. Nested Runs
```python
with mlflow.start_run(run_name="Hyperparameter_Tuning"):
    for alpha in [0.1, 1.0, 10.0]:
        with mlflow.start_run(nested=True):
            model = Ridge(alpha=alpha)
            # Train and log...
```

## 🐛 Troubleshooting

### Issue: MLflow UI not starting
```bash
# Check if port is in use
netstat -ano | findstr :5000

# Use different port
mlflow ui --port 5001
```

### Issue: Experiments not showing
```bash
# Check mlruns directory exists
dir mlruns

# Verify tracking URI
python -c "import mlflow; print(mlflow.get_tracking_uri())"
```

### Issue: Cannot load model
```python
# Check run ID
import mlflow
runs = mlflow.search_runs()
print(runs['run_id'])

# Load with full path
model = mlflow.sklearn.load_model(f"mlruns/1/{run_id}/artifacts/model")
```

## 📚 Best Practices

1. **Consistent Naming**: Use descriptive run names
2. **Log Everything**: Parameters, metrics, artifacts
3. **Use Tags**: Organize experiments with tags
4. **Version Models**: Register important models
5. **Document**: Add notes to runs
6. **Clean Up**: Delete failed/test runs
7. **Backup**: Save mlruns directory

## 🔗 Useful Commands

```bash
# Start UI with specific host
mlflow ui --host 0.0.0.0 --port 5000

# Export run
mlflow runs export --run-id <run_id> --output-dir ./export

# Delete experiment
mlflow experiments delete --experiment-id <id>

# Restore experiment
mlflow experiments restore --experiment-id <id>
```

## 📖 Additional Resources

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [MLflow Tracking](https://mlflow.org/docs/latest/tracking.html)
- [MLflow Models](https://mlflow.org/docs/latest/models.html)
- [MLflow Projects](https://mlflow.org/docs/latest/projects.html)

## 🎓 Learning Path

1. ✅ Run training script
2. ✅ Start MLflow UI
3. ✅ Explore experiments
4. ✅ Compare runs
5. ⬜ Register models
6. ⬜ Deploy models
7. ⬜ Set up remote tracking server

---

**Happy Tracking! 🚀**
