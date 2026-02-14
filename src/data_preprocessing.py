"""
Data Preprocessing Module for Heart Disease Prediction.
Handles data loading, cleaning, encoding, scaling, and splitting.

Author: Senior ML Engineer
Date: 2024
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


class DataPreprocessor:
    """
    A comprehensive data preprocessing class for heart disease prediction.
    
    Handles:
    - Data loading
    - Missing value imputation
    - Categorical encoding
    - Feature scaling
    - Train-test splitting
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the preprocessor.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_names = None
        self.target_column = 'target'
        
    def load_data(self, filepath):
        """
        Load data from CSV file.
        
        Args:
            filepath (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            data = pd.read_csv(filepath)
            print(f"✓ Data loaded successfully from {filepath}")
            print(f"✓ Dataset shape: {data.shape}")
            return data
        except Exception as e:
            print(f"✗ Error loading data: {str(e)}")
            return None
    
    def explore_data(self, data):
        """
        Display basic information about the dataset.
        
        Args:
            data (pd.DataFrame): Input dataset
        """
        print("\n" + "="*80)
        print("DATASET EXPLORATION")
        print("="*80)
        
        print(f"\nDataset Shape: {data.shape}")
        print(f"Number of samples: {data.shape[0]}")
        print(f"Number of features: {data.shape[1]}")
        
        print("\nColumn Names and Types:")
        print("-" * 80)
        print(data.dtypes)
        
        print("\nFirst 5 rows:")
        print("-" * 80)
        print(data.head())
        
        print("\nBasic Statistics:")
        print("-" * 80)
        print(data.describe())
        
        print("\nMissing Values:")
        print("-" * 80)
        missing = data.isnull().sum()
        if missing.sum() > 0:
            print(missing[missing > 0])
        else:
            print("No missing values found!")
        
        print("\nTarget Distribution:")
        print("-" * 80)
        if self.target_column in data.columns:
            print(data[self.target_column].value_counts())
            print(f"\nClass Balance:")
            print(data[self.target_column].value_counts(normalize=True))
        
        print("="*80 + "\n")
    
    def handle_missing_values(self, data):
        """
        Handle missing values in the dataset.
        
        Args:
            data (pd.DataFrame): Input dataset
            
        Returns:
            pd.DataFrame: Dataset with missing values handled
        """
        print("\n→ Handling missing values...")
        
        # Check for missing values
        missing_before = data.isnull().sum().sum()
        
        if missing_before > 0:
            print(f"  Found {missing_before} missing values")
            
            # Separate features and target
            if self.target_column in data.columns:
                X = data.drop(columns=[self.target_column])
                y = data[self.target_column]
                
                # Impute missing values (using median strategy)
                X_imputed = pd.DataFrame(
                    self.imputer.fit_transform(X),
                    columns=X.columns,
                    index=X.index
                )
                
                # Combine back with target
                data = pd.concat([X_imputed, y], axis=1)
            else:
                data = pd.DataFrame(
                    self.imputer.fit_transform(data),
                    columns=data.columns,
                    index=data.index
                )
            
            missing_after = data.isnull().sum().sum()
            print(f"  ✓ Missing values handled. Remaining: {missing_after}")
        else:
            print("  ✓ No missing values found")
        
        return data
    
    def encode_categorical_features(self, data):
        """
        Encode categorical features using one-hot encoding or label encoding.
        
        Args:
            data (pd.DataFrame): Input dataset
            
        Returns:
            pd.DataFrame: Dataset with encoded features
        """
        print("\n→ Encoding categorical features...")
        
        # Identify categorical columns
        categorical_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove target column if present
        if self.target_column in categorical_cols:
            categorical_cols.remove(self.target_column)
        
        if len(categorical_cols) > 0:
            print(f"  Found categorical columns: {categorical_cols}")
            
            # Apply one-hot encoding
            data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)
            print(f"  ✓ Categorical features encoded")
        else:
            print("  ✓ No categorical features to encode")
        
        return data
    
    def prepare_features_target(self, data):
        """
        Separate features and target variable.
        
        Args:
            data (pd.DataFrame): Input dataset
            
        Returns:
            tuple: (X, y) - features and target
        """
        print("\n→ Separating features and target...")
        
        if self.target_column not in data.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in dataset")
        
        X = data.drop(columns=[self.target_column])
        y = data[self.target_column]
        
        self.feature_names = X.columns.tolist()
        
        print(f"  ✓ Features shape: {X.shape}")
        print(f"  ✓ Target shape: {y.shape}")
        print(f"  ✓ Number of features: {len(self.feature_names)}")
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2, stratify=True):
        """
        Split data into training and testing sets.
        
        Args:
            X: Features
            y: Target
            test_size (float): Proportion of data for testing
            stratify (bool): Whether to use stratified splitting
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        print("\n→ Splitting data into train and test sets...")
        
        stratify_param = y if stratify else None
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=self.random_state,
            stratify=stratify_param
        )
        
        print(f"  ✓ Training set size: {X_train.shape[0]} samples")
        print(f"  ✓ Testing set size: {X_test.shape[0]} samples")
        print(f"  ✓ Train/Test split: {(1-test_size)*100:.0f}%/{test_size*100:.0f}%")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
        """
        Scale features using StandardScaler.
        
        Args:
            X_train: Training features
            X_test: Testing features
            
        Returns:
            tuple: (X_train_scaled, X_test_scaled)
        """
        print("\n→ Scaling features...")
        
        # Fit scaler on training data and transform both sets
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrame for better handling
        X_train_scaled = pd.DataFrame(
            X_train_scaled, 
            columns=X_train.columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            X_test_scaled, 
            columns=X_test.columns,
            index=X_test.index
        )
        
        print(f"  ✓ Features scaled using StandardScaler")
        print(f"  ✓ Mean: {X_train_scaled.mean().mean():.6f}")
        print(f"  ✓ Std: {X_train_scaled.std().mean():.6f}")
        
        return X_train_scaled, X_test_scaled
    
    def preprocess_pipeline(self, filepath, test_size=0.2):
        """
        Complete preprocessing pipeline.
        
        Args:
            filepath (str): Path to the CSV file
            test_size (float): Proportion of data for testing
            
        Returns:
            tuple: (X_train, X_test, y_train, y_test, feature_names)
        """
        print("\n" + "="*80)
        print("STARTING DATA PREPROCESSING PIPELINE")
        print("="*80)
        
        # Step 1: Load data
        data = self.load_data(filepath)
        if data is None:
            return None
        
        # Step 2: Explore data
        self.explore_data(data)
        
        # Step 3: Handle missing values
        data = self.handle_missing_values(data)
        
        # Step 4: Encode categorical features
        data = self.encode_categorical_features(data)
        
        # Step 5: Prepare features and target
        X, y = self.prepare_features_target(data)
        
        # Step 6: Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y, test_size)
        
        # Step 7: Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        print("\n" + "="*80)
        print("PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("="*80 + "\n")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, self.feature_names


# Standalone function for quick preprocessing
def preprocess_data(filepath, test_size=0.2, random_state=42):
    """
    Quick preprocessing function.
    
    Args:
        filepath (str): Path to the CSV file
        test_size (float): Proportion of data for testing
        random_state (int): Random seed
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_names)
    """
    preprocessor = DataPreprocessor(random_state=random_state)
    return preprocessor.preprocess_pipeline(filepath, test_size)
