"""
Data Drift Detection Module
Monitors data drift using Evidently
"""

import pandas as pd
import yaml
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.test_suite import TestSuite
from evidently.tests import TestNumberOfDriftedColumns
from pathlib import Path
import json


def load_config():
    """Load configuration from YAML file"""
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_data(config):
    """Load reference and current data"""
    # Reference data (training data)
    train_df = pd.read_csv(config['data']['train_data'])
    
    # Current data (test data as proxy)
    test_df = pd.read_csv(config['data']['test_data'])
    
    print(f"✅ Reference data: {train_df.shape}")
    print(f"✅ Current data: {test_df.shape}")
    
    return train_df, test_df


def generate_drift_report(reference_data, current_data):
    """Generate data drift report"""
    print("\n📊 Generating Data Drift Report...")
    
    # Create report
    report = Report(metrics=[
        DataDriftPreset(),
        DataQualityPreset()
    ])
    
    # Run report
    report.run(reference_data=reference_data, current_data=current_data)
    
    # Save HTML report
    Path('reports').mkdir(parents=True, exist_ok=True)
    report.save_html('reports/drift_report.html')
    print("✅ Drift report saved to: reports/drift_report.html")
    
    return report


def run_drift_tests(reference_data, current_data, threshold=0.5):
    """Run drift detection tests"""
    print("\n🧪 Running Drift Tests...")
    
    # Create test suite
    test_suite = TestSuite(tests=[
        TestNumberOfDriftedColumns(lt=threshold)
    ])
    
    # Run tests
    test_suite.run(reference_data=reference_data, current_data=current_data)
    
    # Save test results
    test_suite.save_html('reports/drift_tests.html')
    print("✅ Drift tests saved to: reports/drift_tests.html")
    
    return test_suite


def analyze_drift_results(report):
    """Analyze and print drift results"""
    print("\n" + "=" * 60)
    print("DRIFT ANALYSIS RESULTS")
    print("=" * 60)
    
    # Get drift metrics
    try:
        drift_metrics = report.as_dict()
        
        # Extract key information
        if 'metrics' in drift_metrics:
            for metric in drift_metrics['metrics']:
                if metric.get('metric') == 'DataDriftTable':
                    result = metric.get('result', {})
                    
                    drift_share = result.get('drift_share', 0)
                    n_drifted = result.get('number_of_drifted_columns', 0)
                    n_columns = result.get('number_of_columns', 0)
                    
                    print(f"\n📊 Overall Drift Statistics:")
                    print(f"   Total Features: {n_columns}")
                    print(f"   Drifted Features: {n_drifted}")
                    print(f"   Drift Share: {drift_share:.2%}")
                    
                    if drift_share > 0.3:
                        print("\n⚠️  WARNING: Significant drift detected!")
                        print("   Recommendation: Consider retraining the model")
                    elif drift_share > 0.1:
                        print("\n⚠️  CAUTION: Moderate drift detected")
                        print("   Recommendation: Monitor closely")
                    else:
                        print("\n✅ No significant drift detected")
                    
                    break
    except Exception as e:
        print(f"⚠️  Could not extract detailed metrics: {str(e)}")
    
    print("=" * 60)


def save_drift_summary(reference_data, current_data):
    """Save drift detection summary"""
    summary = {
        "reference_data_shape": reference_data.shape,
        "current_data_shape": current_data.shape,
        "reference_stats": {
            "mean": reference_data.mean().to_dict(),
            "std": reference_data.std().to_dict()
        },
        "current_stats": {
            "mean": current_data.mean().to_dict(),
            "std": current_data.std().to_dict()
        }
    }
    
    with open('reports/drift_summary.json', 'w') as f:
        json.dump(summary, f, indent=4, default=str)
    
    print("✅ Drift summary saved to: reports/drift_summary.json")


def main():
    """Main execution function"""
    print("=" * 60)
    print("DATA DRIFT DETECTION")
    print("=" * 60)
    
    # Load config
    config = load_config()
    
    # Load data
    reference_data, current_data = load_data(config)
    
    # Remove target column for drift analysis
    if 'prevalentHyp' in reference_data.columns:
        reference_data = reference_data.drop('prevalentHyp', axis=1)
    if 'prevalentHyp' in current_data.columns:
        current_data = current_data.drop('prevalentHyp', axis=1)
    
    # Generate drift report
    report = generate_drift_report(reference_data, current_data)
    
    # Run drift tests
    test_suite = run_drift_tests(reference_data, current_data)
    
    # Analyze results
    analyze_drift_results(report)
    
    # Save summary
    save_drift_summary(reference_data, current_data)
    
    print("\n" + "=" * 60)
    print("✅ DRIFT DETECTION COMPLETED")
    print("=" * 60)
    print("\n📊 View detailed reports:")
    print("   - reports/drift_report.html")
    print("   - reports/drift_tests.html")
    print("   - reports/drift_summary.json")


if __name__ == "__main__":
    main()
