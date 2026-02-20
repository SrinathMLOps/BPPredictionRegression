"""
Data Cleaning Module
Handles missing values, duplicates, outliers, and data type corrections
"""

import pandas as pd
import numpy as np
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_config():
    """Load configuration from YAML file"""
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_data(file_path):
    """Load data from CSV file"""
    df = pd.read_csv(file_path)
    print(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def check_missing_values(df):
    """Check and report missing values"""
    print("\n📊 Missing Values Analysis:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Missing_Count': missing,
        'Percentage': missing_pct
    })
    print(missing_df[missing_df['Missing_Count'] > 0])
    
    if missing.sum() == 0:
        print("   ✅ No missing values found")
    
    return missing


def handle_missing_values(df):
    """Handle missing values based on column type"""
    df_clean = df.copy()
    
    # Fill numerical columns with median
    numerical_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col].fillna(df_clean[col].median(), inplace=True)
            print(f"   - Filled {col} with median")
    
    # Fill categorical columns with mode
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
            print(f"   - Filled {col} with mode")
    
    return df_clean


def remove_duplicates(df):
    """Remove duplicate rows"""
    initial_rows = len(df)
    df_clean = df.drop_duplicates()
    removed_rows = initial_rows - len(df_clean)
    
    print(f"\n🔍 Duplicate Check:")
    print(f"   - Duplicates removed: {removed_rows}")
    
    return df_clean


def detect_outliers(df, column):
    """Detect outliers using IQR method"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return len(outliers), lower_bound, upper_bound


def handle_outliers(df):
    """Detect and report outliers (not removing, just capping)"""
    print("\n📈 Outlier Analysis:")
    
    numerical_cols = ['age', 'BMI', 'heartRate']
    df_clean = df.copy()
    
    for col in numerical_cols:
        if col in df_clean.columns:
            outlier_count, lower, upper = detect_outliers(df_clean, col)
            print(f"   - {col}: {outlier_count} outliers detected")
            
            # Cap outliers instead of removing
            df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
    
    return df_clean


def validate_data_types(df):
    """Validate and correct data types"""
    print("\n🔧 Data Type Validation:")
    print(df.dtypes)
    
    df_clean = df.copy()
    
    # Ensure categorical columns are correct type
    if 'currentSmoker' in df_clean.columns:
        df_clean['currentSmoker'] = df_clean['currentSmoker'].astype(int)
    
    if 'prevalentHyp' in df_clean.columns:
        df_clean['prevalentHyp'] = df_clean['prevalentHyp'].astype(int)
    
    return df_clean


def generate_cleaning_report(df_original, df_cleaned):
    """Generate summary report of cleaning operations"""
    print("\n" + "=" * 60)
    print("CLEANING SUMMARY REPORT")
    print("=" * 60)
    print(f"Original shape: {df_original.shape}")
    print(f"Cleaned shape: {df_cleaned.shape}")
    print(f"Rows removed: {df_original.shape[0] - df_cleaned.shape[0]}")
    print(f"Missing values before: {df_original.isnull().sum().sum()}")
    print(f"Missing values after: {df_cleaned.isnull().sum().sum()}")
    print("=" * 60)


def main():
    """Main execution function"""
    print("=" * 60)
    print("STAGE 2: DATA CLEANING")
    print("=" * 60)
    
    # Load config
    config = load_config()
    
    # Load data
    df = load_data(config['data']['raw_data'])
    df_original = df.copy()
    
    # Check missing values
    check_missing_values(df)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Remove duplicates
    df = remove_duplicates(df)
    
    # Handle outliers
    df = handle_outliers(df)
    
    # Validate data types
    df = validate_data_types(df)
    
    # Generate report
    generate_cleaning_report(df_original, df)
    
    # Save cleaned data
    output_path = config['data']['processed_data']
    df.to_csv(output_path, index=False)
    print(f"\n✅ Cleaned data saved to: {output_path}")
    
    print("\n" + "=" * 60)
    print("✅ DATA CLEANING COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
