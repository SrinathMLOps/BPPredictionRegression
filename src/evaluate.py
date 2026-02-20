"""
Model Evaluation Module
Evaluates trained model on test data
"""

import pandas as pd
import numpy as np
import yaml
import joblib
import json
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                            classification_report, confusion_matrix, roc_auc_score)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_config():
    """Load configuration from YAML file"""
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_test_data(config):
    """Load test data"""
    test_df = pd.read_csv(config['data']['test_data'])
    
    X_test = test_df.drop('prevalentHyp', axis=1)
    y_test = test_df['prevalentHyp']
    
    print(f"✅ Test data loaded: {X_test.shape}")
    return X_test, y_test


def load_model():
    """Load trained model"""
    model = joblib.load('models/model.pkl')
    print("✅ Model loaded successfully")
    return model


def evaluate_regression_metrics(y_true, y_pred):
    """Calculate regression metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'mae': float(mae),
        'rmse': float(rmse),
        'r2_score': float(r2)
    }
    
    return metrics


def evaluate_classification_metrics(y_true, y_pred_proba, threshold=0.5):
    """Evaluate as classification problem"""
    y_pred_class = (y_pred_proba >= threshold).astype(int)
    
    # Ensure binary values
    y_pred_class = np.clip(y_pred_class, 0, 1)
    
    # Classification metrics
    report = classification_report(y_true, y_pred_class, output_dict=True)
    cm = confusion_matrix(y_true, y_pred_class)
    
    try:
        auc = roc_auc_score(y_true, y_pred_proba)
    except:
        auc = 0.0
    
    metrics = {
        'accuracy': float(report['accuracy']),
        'precision': float(report['1']['precision']) if '1' in report else 0.0,
        'recall': float(report['1']['recall']) if '1' in report else 0.0,
        'f1_score': float(report['1']['f1-score']) if '1' in report else 0.0,
        'auc_roc': float(auc),
        'confusion_matrix': cm.tolist()
    }
    
    return metrics, cm


def plot_predictions(y_true, y_pred):
    """Plot actual vs predicted values"""
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('Actual Values')
    plt.ylabel('Predicted Values')
    plt.title('Actual vs Predicted Values')
    plt.tight_layout()
    
    Path('reports').mkdir(parents=True, exist_ok=True)
    plt.savefig('reports/predictions_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved predictions plot")


def plot_residuals(y_true, y_pred):
    """Plot residuals"""
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Residual plot
    axes[0].scatter(y_pred, residuals, alpha=0.5)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel('Predicted Values')
    axes[0].set_ylabel('Residuals')
    axes[0].set_title('Residual Plot')
    
    # Residual distribution
    axes[1].hist(residuals, bins=30, edgecolor='black')
    axes[1].set_xlabel('Residuals')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Residual Distribution')
    
    plt.tight_layout()
    plt.savefig('reports/residuals_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved residuals plot")


def plot_confusion_matrix(cm):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Hypertension', 'Hypertension'],
                yticklabels=['No Hypertension', 'Hypertension'])
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('reports/confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Saved confusion matrix plot")


def save_metrics(regression_metrics, classification_metrics):
    """Save all metrics to JSON file"""
    all_metrics = {
        'regression_metrics': regression_metrics,
        'classification_metrics': classification_metrics
    }
    
    Path('reports').mkdir(parents=True, exist_ok=True)
    with open('reports/metrics.json', 'w') as f:
        json.dump(all_metrics, f, indent=4)
    
    print("✅ Saved metrics to reports/metrics.json")


def print_evaluation_summary(regression_metrics, classification_metrics):
    """Print evaluation summary"""
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    
    print("\n📊 Regression Metrics:")
    print(f"   MAE:  {regression_metrics['mae']:.4f}")
    print(f"   RMSE: {regression_metrics['rmse']:.4f}")
    print(f"   R²:   {regression_metrics['r2_score']:.4f}")
    
    print("\n📊 Classification Metrics (threshold=0.5):")
    print(f"   Accuracy:  {classification_metrics['accuracy']:.4f}")
    print(f"   Precision: {classification_metrics['precision']:.4f}")
    print(f"   Recall:    {classification_metrics['recall']:.4f}")
    print(f"   F1-Score:  {classification_metrics['f1_score']:.4f}")
    print(f"   AUC-ROC:   {classification_metrics['auc_roc']:.4f}")
    
    print("\n📊 Confusion Matrix:")
    cm = np.array(classification_metrics['confusion_matrix'])
    print(f"   TN: {cm[0][0]}, FP: {cm[0][1]}")
    print(f"   FN: {cm[1][0]}, TP: {cm[1][1]}")
    
    print("=" * 60)


def main():
    """Main execution function"""
    print("=" * 60)
    print("STAGE 5: MODEL EVALUATION")
    print("=" * 60)
    
    # Load config
    config = load_config()
    
    # Load test data
    X_test, y_test = load_test_data(config)
    
    # Load model
    model = load_model()
    
    # Make predictions
    print("\n🔮 Making predictions...")
    y_pred = model.predict(X_test)
    
    # Clip predictions to [0, 1] range for classification
    y_pred_clipped = np.clip(y_pred, 0, 1)
    
    # Evaluate regression metrics
    regression_metrics = evaluate_regression_metrics(y_test, y_pred)
    
    # Evaluate classification metrics
    classification_metrics, cm = evaluate_classification_metrics(y_test, y_pred_clipped)
    
    # Generate plots
    print("\n📈 Generating visualizations...")
    plot_predictions(y_test, y_pred)
    plot_residuals(y_test, y_pred)
    plot_confusion_matrix(cm)
    
    # Save metrics
    save_metrics(regression_metrics, classification_metrics)
    
    # Print summary
    print_evaluation_summary(regression_metrics, classification_metrics)
    
    print("\n" + "=" * 60)
    print("✅ MODEL EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
