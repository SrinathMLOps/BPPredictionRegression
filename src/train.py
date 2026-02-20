"""
Model Training Module
Trains multiple models with MLflow tracking
"""

import pandas as pd
import numpy as np
import yaml
import mlflow
import mlflow.sklearn
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


def load_config():
    """Load configuration from YAML file"""
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_train_data(config):
    """Load training data"""
    train_df = pd.read_csv(config['data']['train_data'])
    
    X_train = train_df.drop('prevalentHyp', axis=1)
    y_train = train_df['prevalentHyp']
    
    print(f"✅ Training data loaded: {X_train.shape}")
    return X_train, y_train


def setup_mlflow(config):
    """Setup MLflow experiment"""
    mlflow.set_tracking_uri(config['mlflow']['tracking_uri'])
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    print(f"✅ MLflow experiment: {config['mlflow']['experiment_name']}")


def train_ridge_regression(X_train, y_train, config):
    """Train Ridge Regression model"""
    print("\n" + "=" * 60)
    print("Training Ridge Regression")
    print("=" * 60)
    
    with mlflow.start_run(run_name="Ridge_Regression"):
        # Get parameters
        alpha = config['model']['ridge']['alpha']
        
        # Train model
        model = Ridge(alpha=alpha, random_state=config['model']['random_state'])
        model.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, 
                                    cv=config['model']['cv_folds'], 
                                    scoring='neg_mean_absolute_error')
        cv_mae = -cv_scores.mean()
        
        # Predictions
        y_pred = model.predict(X_train)
        
        # Metrics
        mae = mean_absolute_error(y_train, y_pred)
        rmse = np.sqrt(mean_squared_error(y_train, y_pred))
        r2 = r2_score(y_train, y_pred)
        
        # Log parameters
        mlflow.log_param("model_type", "Ridge")
        mlflow.log_param("alpha", alpha)
        
        # Log metrics
        mlflow.log_metric("train_mae", mae)
        mlflow.log_metric("train_rmse", rmse)
        mlflow.log_metric("train_r2", r2)
        mlflow.log_metric("cv_mae", cv_mae)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"   MAE: {mae:.4f}")
        print(f"   RMSE: {rmse:.4f}")
        print(f"   R²: {r2:.4f}")
        print(f"   CV MAE: {cv_mae:.4f}")
        
        return model, {"mae": mae, "rmse": rmse, "r2": r2, "cv_mae": cv_mae}


def train_lasso_regression(X_train, y_train, config):
    """Train Lasso Regression model"""
    print("\n" + "=" * 60)
    print("Training Lasso Regression")
    print("=" * 60)
    
    with mlflow.start_run(run_name="Lasso_Regression"):
        # Get parameters
        alpha = config['model']['lasso']['alpha']
        
        # Train model
        model = Lasso(alpha=alpha, random_state=config['model']['random_state'])
        model.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, 
                                    cv=config['model']['cv_folds'], 
                                    scoring='neg_mean_absolute_error')
        cv_mae = -cv_scores.mean()
        
        # Predictions
        y_pred = model.predict(X_train)
        
        # Metrics
        mae = mean_absolute_error(y_train, y_pred)
        rmse = np.sqrt(mean_squared_error(y_train, y_pred))
        r2 = r2_score(y_train, y_pred)
        
        # Log parameters
        mlflow.log_param("model_type", "Lasso")
        mlflow.log_param("alpha", alpha)
        
        # Log metrics
        mlflow.log_metric("train_mae", mae)
        mlflow.log_metric("train_rmse", rmse)
        mlflow.log_metric("train_r2", r2)
        mlflow.log_metric("cv_mae", cv_mae)
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"   MAE: {mae:.4f}")
        print(f"   RMSE: {rmse:.4f}")
        print(f"   R²: {r2:.4f}")
        print(f"   CV MAE: {cv_mae:.4f}")
        
        return model, {"mae": mae, "rmse": rmse, "r2": r2, "cv_mae": cv_mae}


def train_random_forest(X_train, y_train, config):
    """Train Random Forest Regressor"""
    print("\n" + "=" * 60)
    print("Training Random Forest Regressor")
    print("=" * 60)
    
    with mlflow.start_run(run_name="Random_Forest"):
        # Get parameters
        n_estimators = config['model']['random_forest']['n_estimators']
        max_depth = config['model']['random_forest']['max_depth']
        min_samples_split = config['model']['random_forest']['min_samples_split']
        
        # Train model
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=config['model']['random_state'],
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, 
                                    cv=config['model']['cv_folds'], 
                                    scoring='neg_mean_absolute_error')
        cv_mae = -cv_scores.mean()
        
        # Predictions
        y_pred = model.predict(X_train)
        
        # Metrics
        mae = mean_absolute_error(y_train, y_pred)
        rmse = np.sqrt(mean_squared_error(y_train, y_pred))
        r2 = r2_score(y_train, y_pred)
        
        # Log parameters
        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("min_samples_split", min_samples_split)
        
        # Log metrics
        mlflow.log_metric("train_mae", mae)
        mlflow.log_metric("train_rmse", rmse)
        mlflow.log_metric("train_r2", r2)
        mlflow.log_metric("cv_mae", cv_mae)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n📊 Feature Importance:")
        print(feature_importance.to_string(index=False))
        
        # Log model
        mlflow.sklearn.log_model(model, "model")
        
        print(f"\n   MAE: {mae:.4f}")
        print(f"   RMSE: {rmse:.4f}")
        print(f"   R²: {r2:.4f}")
        print(f"   CV MAE: {cv_mae:.4f}")
        
        return model, {"mae": mae, "rmse": rmse, "r2": r2, "cv_mae": cv_mae}


def select_best_model(models_results):
    """Select best model based on CV MAE"""
    best_model_name = min(models_results, key=lambda x: models_results[x]['metrics']['cv_mae'])
    best_model = models_results[best_model_name]['model']
    best_metrics = models_results[best_model_name]['metrics']
    
    print("\n" + "=" * 60)
    print("BEST MODEL SELECTION")
    print("=" * 60)
    print(f"Best Model: {best_model_name}")
    print(f"CV MAE: {best_metrics['cv_mae']:.4f}")
    print(f"Train MAE: {best_metrics['mae']:.4f}")
    print(f"Train RMSE: {best_metrics['rmse']:.4f}")
    print(f"Train R²: {best_metrics['r2']:.4f}")
    
    return best_model, best_model_name


def save_best_model(model, model_name):
    """Save the best model"""
    Path('models').mkdir(parents=True, exist_ok=True)
    model_path = 'models/model.pkl'
    joblib.dump(model, model_path)
    print(f"\n✅ Best model ({model_name}) saved to: {model_path}")


def main():
    """Main execution function"""
    print("=" * 60)
    print("STAGE 4: MODEL TRAINING")
    print("=" * 60)
    
    # Load config
    config = load_config()
    
    # Setup MLflow
    setup_mlflow(config)
    
    # Load training data
    X_train, y_train = load_train_data(config)
    
    # Train models
    models_results = {}
    
    ridge_model, ridge_metrics = train_ridge_regression(X_train, y_train, config)
    models_results['Ridge'] = {'model': ridge_model, 'metrics': ridge_metrics}
    
    lasso_model, lasso_metrics = train_lasso_regression(X_train, y_train, config)
    models_results['Lasso'] = {'model': lasso_model, 'metrics': lasso_metrics}
    
    rf_model, rf_metrics = train_random_forest(X_train, y_train, config)
    models_results['RandomForest'] = {'model': rf_model, 'metrics': rf_metrics}
    
    # Select and save best model
    best_model, best_model_name = select_best_model(models_results)
    save_best_model(best_model, best_model_name)
    
    print("\n" + "=" * 60)
    print("✅ MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print("\n💡 View results in MLflow UI:")
    print("   Run: mlflow ui")
    print("   Access: http://localhost:5000")


if __name__ == "__main__":
    main()
