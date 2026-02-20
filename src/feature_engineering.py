"""
Feature Engineering Module
Creates new features, encodes categorical variables, and scales numerical features
"""

import pandas as pd
import numpy as np
import yaml
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path


def load_config():
    """Load configuration from YAML file"""
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_data(file_path):
    """Load cleaned data"""
    df = pd.read_csv(file_path)
    print(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def create_bmi_categories(df):
    """Create BMI categories based on WHO standards"""
    df_fe = df.copy()
    
    def categorize_bmi(bmi):
        if bmi < 18.5:
            return 0  # Underweight
        elif 18.5 <= bmi < 25:
            return 1  # Normal
        elif 25 <= bmi < 30:
            return 2  # Overweight
        else:
            return 3  # Obese
    
    df_fe['BMI_category'] = df_fe['BMI'].apply(categorize_bmi)
    print("✅ Created BMI_category feature")
    
    return df_fe


def create_age_groups(df):
    """Create age groups"""
    df_fe = df.copy()
    
    df_fe['age_group'] = pd.cut(df_fe['age'], 
                                 bins=[0, 35, 45, 55, 100], 
                                 labels=[0, 1, 2, 3])
    df_fe['age_group'] = df_fe['age_group'].astype(int)
    print("✅ Created age_group feature")
    
    return df_fe


def create_interaction_features(df):
    """Create interaction features"""
    df_fe = df.copy()
    
    # BMI * Age interaction
    df_fe['BMI_age_interaction'] = df_fe['BMI'] * df_fe['age']
    
    # Heart rate risk (high heart rate + high BMI)
    df_fe['heart_bmi_risk'] = (df_fe['heartRate'] > 80).astype(int) * (df_fe['BMI'] > 25).astype(int)
    
    print("✅ Created interaction features")
    
    return df_fe


def create_risk_score(df):
    """Create a composite risk score"""
    df_fe = df.copy()
    
    # Simple risk score based on multiple factors
    risk_score = 0
    
    # Age risk
    risk_score += (df_fe['age'] > 50).astype(int) * 2
    
    # BMI risk
    risk_score += (df_fe['BMI'] > 25).astype(int) * 2
    
    # Smoking risk
    risk_score += (df_fe['currentSmoker'] == 1).astype(int) * 3
    
    # Heart rate risk
    risk_score += (df_fe['heartRate'] > 80).astype(int) * 1
    
    df_fe['risk_score'] = risk_score
    print("✅ Created risk_score feature")
    
    return df_fe


def encode_categorical_features(df, config):
    """Encode categorical features"""
    df_fe = df.copy()
    
    # Education is already numerical (1-4)
    # currentSmoker: 1=Yes, 2=No -> convert to 1=Yes, 0=No
    if 'currentSmoker' in df_fe.columns:
        df_fe['is_smoker'] = (df_fe['currentSmoker'] == 1).astype(int)
    
    print("✅ Encoded categorical features")
    
    return df_fe


def scale_numerical_features(df, config, fit_scaler=True):
    """Scale numerical features using StandardScaler"""
    df_fe = df.copy()
    
    numerical_features = ['age', 'BMI', 'heartRate', 'BMI_age_interaction', 'risk_score']
    
    if fit_scaler:
        scaler = StandardScaler()
        df_fe[numerical_features] = scaler.fit_transform(df_fe[numerical_features])
        
        # Save scaler
        Path('models').mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, 'models/scaler.pkl')
        print("✅ Fitted and saved scaler")
    else:
        scaler = joblib.load('models/scaler.pkl')
        df_fe[numerical_features] = scaler.transform(df_fe[numerical_features])
        print("✅ Applied existing scaler")
    
    return df_fe


def select_features(df, config):
    """Select final features for modeling"""
    feature_columns = [
        'education',
        'age',
        'BMI',
        'is_smoker',
        'heartRate',
        'BMI_category',
        'age_group',
        'BMI_age_interaction',
        'heart_bmi_risk',
        'risk_score'
    ]
    
    target_column = config['features']['target']
    
    X = df[feature_columns]
    y = df[target_column]
    
    print(f"\n📊 Feature Selection:")
    print(f"   - Features: {len(feature_columns)}")
    print(f"   - Target: {target_column}")
    print(f"   - Feature list: {feature_columns}")
    
    return X, y


def split_data(X, y, config):
    """Split data into train and test sets"""
    test_size = config['model']['test_size']
    random_state = config['model']['random_state']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y
    )
    
    print(f"\n📊 Data Split:")
    print(f"   - Train size: {X_train.shape[0]} ({(1-test_size)*100:.0f}%)")
    print(f"   - Test size: {X_test.shape[0]} ({test_size*100:.0f}%)")
    print(f"   - Train positive class: {y_train.sum()} ({y_train.mean()*100:.1f}%)")
    print(f"   - Test positive class: {y_test.sum()} ({y_test.mean()*100:.1f}%)")
    
    return X_train, X_test, y_train, y_test


def save_processed_data(X_train, X_test, y_train, y_test, config):
    """Save processed train and test data"""
    train_df = X_train.copy()
    train_df['prevalentHyp'] = y_train.values
    
    test_df = X_test.copy()
    test_df['prevalentHyp'] = y_test.values
    
    train_df.to_csv(config['data']['train_data'], index=False)
    test_df.to_csv(config['data']['test_data'], index=False)
    
    print(f"\n✅ Saved train data to: {config['data']['train_data']}")
    print(f"✅ Saved test data to: {config['data']['test_data']}")


def main():
    """Main execution function"""
    print("=" * 60)
    print("STAGE 3: FEATURE ENGINEERING")
    print("=" * 60)
    
    # Load config
    config = load_config()
    
    # Load cleaned data
    df = load_data(config['data']['processed_data'])
    
    # Create new features
    print("\n🔧 Creating Features:")
    df = create_bmi_categories(df)
    df = create_age_groups(df)
    df = create_interaction_features(df)
    df = create_risk_score(df)
    df = encode_categorical_features(df, config)
    
    # Select features
    X, y = select_features(df, config)
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y, config)
    
    # Scale features (fit on train only)
    X_train_scaled = scale_numerical_features(
        pd.DataFrame(X_train, columns=X.columns), 
        config, 
        fit_scaler=True
    )
    X_test_scaled = scale_numerical_features(
        pd.DataFrame(X_test, columns=X.columns), 
        config, 
        fit_scaler=False
    )
    
    # Save processed data
    save_processed_data(X_train_scaled, X_test_scaled, y_train, y_test, config)
    
    print("\n" + "=" * 60)
    print("✅ FEATURE ENGINEERING COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
