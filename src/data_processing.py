"""
Data loading and preprocessing utilities for HeatScape Impact Predictor.
Handles data cleaning, feature engineering, and preparation for ML models.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import os

class HeatScapeDataProcessor:
    """
    Data processor for HeatScape worker safety analysis.
    
    Handles data loading, cleaning, and feature engineering for ML models.
    """
    
    def __init__(self, data_path='../data/worker_data.csv'):
        """
        Initialize the data processor.
        
        Args:
            data_path (str): Path to the worker data CSV file
        """
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.data = None
        self.X = None
        self.y_regression = None
        self.y_classification = None
        
    def load_data(self):
        """Load the worker safety dataset."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        self.data = pd.read_csv(self.data_path)
        print(f"Loaded {len(self.data)} records with {len(self.data.columns)} features")
        
        return self.data
    
    def clean_data(self):
        """Clean and validate the dataset."""
        if self.data is None:
            self.load_data()
        
        # Remove any potential duplicates
        initial_rows = len(self.data)
        self.data = self.data.drop_duplicates(subset=['worker_id'])
        if len(self.data) < initial_rows:
            print(f"Removed {initial_rows - len(self.data)} duplicate records")
        
        # Handle missing values (if any)
        missing_counts = self.data.isnull().sum()
        if missing_counts.sum() > 0:
            print("Missing values found:")
            print(missing_counts[missing_counts > 0])
            # Fill numeric missing values with median
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            self.data[numeric_cols] = self.data[numeric_cols].fillna(self.data[numeric_cols].median())
        
        # Validate data ranges
        self.data['worker_age'] = self.data['worker_age'].clip(18, 60)
        self.data['site_temperature'] = self.data['site_temperature'].clip(25, 45)
        self.data['hours_worked_daily'] = self.data['hours_worked_daily'].clip(6, 12)
        self.data['site_safety_rating'] = self.data['site_safety_rating'].clip(1, 5)
        
        print("Data cleaning completed")
        return self.data
    
    def engineer_features(self):
        """Create additional features for better model performance."""
        if self.data is None:
            self.load_data()
        
        # Temperature-based features
        self.data['temp_severity_score'] = np.where(
            self.data['site_temperature'] >= 40, 3,
            np.where(self.data['site_temperature'] >= 35, 2,
                    np.where(self.data['site_temperature'] >= 30, 1, 0))
        )
        
        # Work intensity score
        self.data['work_intensity'] = (
            (self.data['hours_worked_daily'] - 8) / 2 +  # Normalized hours above 8
            (self.data['site_temperature'] - 30) / 10    # Normalized temperature above 30
        )
        
        # Experience-age ratio
        self.data['experience_ratio'] = self.data['experience_years'] / (self.data['worker_age'] - 17)
        self.data['experience_ratio'] = self.data['experience_ratio'].fillna(0).clip(0, 1)
        
        # Safety-temperature interaction
        self.data['safety_temp_interaction'] = (
            self.data['site_safety_rating'] * (40 - self.data['site_temperature']) / 10
        )
        
        # Risk composite score
        self.data['composite_risk_score'] = (
            (5 - self.data['site_safety_rating']) * 0.3 +
            self.data['temp_severity_score'] * 0.4 +
            ((self.data['hours_worked_daily'] - 8) / 4) * 0.3
        )
        
        # Binary derived features
        self.data['extreme_temperature'] = self.data['site_temperature'] >= 40
        self.data['long_hours'] = self.data['hours_worked_daily'] >= 10
        self.data['high_experience'] = self.data['experience_years'] >= 10
        
        print(f"Feature engineering completed. Total features: {len(self.data.columns)}")
        return self.data
    
    def prepare_features_for_ml(self, target_type='regression'):
        """
        Prepare features for machine learning models.
        
        Args:
            target_type (str): 'regression' for injury prediction, 'classification' for risk prediction
        
        Returns:
            tuple: (X, y) prepared for ML training
        """
        if self.data is None:
            self.clean_data()
            self.engineer_features()
        
        # Select features for ML
        categorical_features = ['region', 'site_type', 'company_size', 'temperature_risk_category']
        numerical_features = [
            'worker_age', 'site_temperature', 'hours_worked_daily', 'experience_years',
            'site_safety_rating', 'temp_severity_score', 'work_intensity', 
            'experience_ratio', 'safety_temp_interaction', 'composite_risk_score'
        ]
        binary_features = ['cap_usage', 'extreme_temperature', 'long_hours', 'high_experience']
        
        # Encode categorical features
        df_ml = self.data.copy()
        for col in categorical_features:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df_ml[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df_ml[col])
            else:
                df_ml[f'{col}_encoded'] = self.label_encoders[col].transform(df_ml[col])
        
        # Prepare feature matrix
        encoded_categorical = [f'{col}_encoded' for col in categorical_features]
        all_features = numerical_features + binary_features + encoded_categorical
        
        X = df_ml[all_features].astype(float)
        
        # Prepare target variable based on type
        if target_type == 'regression':
            # Target: injury reduction percentage for cap users, predicted injury incidents for non-users
            y = df_ml['injury_reduction_pct'].copy()
            # For non-cap users, use actual injury incidents as baseline
            non_cap_mask = df_ml['cap_usage'] == False
            y.loc[non_cap_mask] = 0  # No reduction for non-users
        elif target_type == 'classification':
            # Target: high-risk site classification
            y = df_ml['high_risk_site'].astype(int)
        else:
            raise ValueError("target_type must be 'regression' or 'classification'")
        
        self.X = X
        if target_type == 'regression':
            self.y_regression = y
        else:
            self.y_classification = y
        
        return X, y
    
    def get_train_test_split(self, target_type='regression', test_size=0.2, random_state=42):
        """
        Get train-test split for the specified target type.
        
        Args:
            target_type (str): 'regression' or 'classification'
            test_size (float): Proportion of test set
            random_state (int): Random seed
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        X, y = self.prepare_features_for_ml(target_type)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, 
            stratify=y if target_type == 'classification' else None
        )
        
        # Scale numerical features
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        
        # Get indices of numerical features for scaling
        numerical_indices = []
        for i, col in enumerate(X.columns):
            if any(feat in col for feat in ['worker_age', 'site_temperature', 'hours_worked', 
                                           'experience_years', 'site_safety_rating', 'temp_severity',
                                           'work_intensity', 'experience_ratio', 'safety_temp', 
                                           'composite_risk']):
                numerical_indices.append(i)
        
        if numerical_indices:
            X_train_scaled.iloc[:, numerical_indices] = self.scaler.fit_transform(
                X_train.iloc[:, numerical_indices]
            )
            X_test_scaled.iloc[:, numerical_indices] = self.scaler.transform(
                X_test.iloc[:, numerical_indices]
            )
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def get_feature_names(self):
        """Get the names of features used in ML models."""
        if self.X is not None:
            return list(self.X.columns)
        else:
            raise ValueError("Features not prepared yet. Call prepare_features_for_ml() first.")
    
    def get_data_summary(self):
        """Get a summary of the loaded data."""
        if self.data is None:
            self.load_data()
            
        summary = {
            'total_records': len(self.data),
            'cap_usage_rate': self.data['cap_usage'].mean(),
            'avg_injury_reduction': self.data[self.data['cap_usage']]['injury_reduction_pct'].mean(),
            'high_risk_sites': self.data['high_risk_site'].mean(),
            'avg_temperature': self.data['site_temperature'].mean(),
            'regions': self.data['region'].nunique(),
            'unique_workers': self.data['worker_id'].nunique()
        }
        
        return summary

def main():
    """Demonstrate data processing capabilities."""
    print("HeatScape Data Processing Demo")
    print("=" * 50)
    
    # Initialize processor
    processor = HeatScapeDataProcessor()
    
    # Load and process data
    data = processor.load_data()
    cleaned_data = processor.clean_data()
    featured_data = processor.engineer_features()
    
    # Get summary
    summary = processor.get_data_summary()
    print("\nData Summary:")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")
    
    # Prepare data for regression
    print("\nPreparing data for regression...")
    X_reg, y_reg = processor.prepare_features_for_ml('regression')
    print(f"Regression features shape: {X_reg.shape}")
    print(f"Regression target shape: {y_reg.shape}")
    
    # Prepare data for classification
    print("\nPreparing data for classification...")
    X_clf, y_clf = processor.prepare_features_for_ml('classification')
    print(f"Classification features shape: {X_clf.shape}")
    print(f"Classification target distribution:")
    print(pd.Series(y_clf).value_counts(normalize=True))
    
    print("\nFeatures used:")
    print(processor.get_feature_names()[:10], "... and more")

if __name__ == "__main__":
    main()