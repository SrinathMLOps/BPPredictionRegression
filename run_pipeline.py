"""
Complete Pipeline Runner
Executes all stages of the ML pipeline
"""

import subprocess
import sys
import time
from pathlib import Path


def print_header(message):
    """Print formatted header"""
    print("\n" + "=" * 70)
    print(f"  {message}")
    print("=" * 70 + "\n")


def run_stage(stage_name, script_path):
    """Run a pipeline stage"""
    print_header(f"STAGE: {stage_name}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            check=True,
            capture_output=False
        )
        
        elapsed_time = time.time() - start_time
        print(f"\n✅ {stage_name} completed in {elapsed_time:.2f} seconds")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {stage_name} failed with error code {e.returncode}")
        return False


def main():
    """Main pipeline execution"""
    print_header("BP PREDICTION - COMPLETE ML PIPELINE")
    print("This will run all stages of the ML pipeline:")
    print("1. Data Ingestion")
    print("2. Data Cleaning")
    print("3. Feature Engineering")
    print("4. Model Training (with MLflow)")
    print("5. Model Evaluation")
    print("6. Drift Detection")
    print("\nPress Ctrl+C to cancel...")
    
    try:
        time.sleep(3)
    except KeyboardInterrupt:
        print("\n\n❌ Pipeline cancelled by user")
        sys.exit(0)
    
    # Pipeline stages
    stages = [
        ("Data Ingestion", "src/data_ingest.py"),
        ("Data Cleaning", "src/data_cleaning.py"),
        ("Feature Engineering", "src/feature_engineering.py"),
        ("Model Training", "src/train.py"),
        ("Model Evaluation", "src/evaluate.py"),
        ("Drift Detection", "monitoring/drift_check.py")
    ]
    
    # Track results
    results = {}
    total_start = time.time()
    
    # Run each stage
    for stage_name, script_path in stages:
        success = run_stage(stage_name, script_path)
        results[stage_name] = success
        
        if not success:
            print(f"\n❌ Pipeline stopped due to failure in: {stage_name}")
            break
    
    # Summary
    total_time = time.time() - total_start
    
    print_header("PIPELINE EXECUTION SUMMARY")
    
    for stage_name, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"{status}: {stage_name}")
    
    print(f"\nTotal execution time: {total_time:.2f} seconds")
    
    if all(results.values()):
        print("\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print("\n📊 Next Steps:")
        print("   1. View MLflow UI: mlflow ui")
        print("   2. Check reports in: reports/")
        print("   3. Test API: python api/main.py")
        print("   4. View EDA: notebooks/01_eda.ipynb")
    else:
        print("\n❌ PIPELINE COMPLETED WITH ERRORS")
        print("   Check the logs above for details")
        sys.exit(1)


if __name__ == "__main__":
    main()
