"""
Data Ingestion Module
Loads raw data and performs initial validation
"""

import pandas as pd
import yaml
import os
from pathlib import Path


def load_config():
    """Load configuration from YAML file"""
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        'data/raw',
        'data/processed',
        'reports',
        'models',
        'mlruns'
    ]
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    print("✅ Directories created successfully")


def ingest_data(source_path, destination_path):
    """
    Load data from source and save to raw data directory
    
    Args:
        source_path: Path to source CSV file
        destination_path: Path to save raw data
    """
    try:
        # Load data
        df = pd.read_csv(source_path)
        print(f"✅ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        
        # Basic validation
        print("\n📊 Dataset Info:")
        print(f"   - Shape: {df.shape}")
        print(f"   - Columns: {list(df.columns)}")
        print(f"   - Missing values: {df.isnull().sum().sum()}")
        
        # Save to raw directory
        df.to_csv(destination_path, index=False)
        print(f"✅ Data saved to: {destination_path}")
        
        return df
        
    except Exception as e:
        print(f"❌ Error during data ingestion: {str(e)}")
        raise


def main():
    """Main execution function"""
    print("=" * 60)
    print("STAGE 1: DATA INGESTION")
    print("=" * 60)
    
    # Create directories
    create_directories()
    
    # Load config
    config = load_config()
    
    # Ingest data
    source_file = "Hypertension_data.csv"
    destination_file = config['data']['raw_data']
    
    df = ingest_data(source_file, destination_file)
    
    print("\n" + "=" * 60)
    print("✅ DATA INGESTION COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
