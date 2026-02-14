"""
Machine Learning Models Module for Heart Disease Prediction.
Contains model definitions, training, and hyperparameter tuning.

Author: Senior ML Engineer
Date: 2024
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
import warnings
warnings.filterwarnings('ignore')


class HeartDiseaseModels:
    """
    Class containing all machine learning models for heart disease prediction.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize all models with default parameters.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_models = {}
        self.best_params = {}
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all models with default parameters."""
        
        self.models = {
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                max_iter=1000
            ),
            
            'Decision Tree': DecisionTreeClassifier(
                random_state=self.random_state
            ),
            
            'Random Forest': RandomForestClassifier(
                random_state=self.random_state,
                n_estimators=100
            ),
            
            'Neural Network': MLPClassifier(
                random_state=self.random_state,
                max_iter=1000,
                early_stopping=True
            )
        }
        
        print("✓ All models initialized successfully")
    
    def get_hyperparameter_grids(self):
        """
        Define hyperparameter grids for GridSearchCV.
        
        Returns:
            dict: Dictionary of parameter grids for each model
        """
        param_grids = {
            'Logistic Regression': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l2'],
                'solver': ['lbfgs', 'liblinear']
            },
            
            'Decision Tree': {
                'max_depth': [3, 5, 7, 10, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'criterion': ['gini', 'entropy']
            },
            
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2']
            },
            
            'Neural Network': {
                'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
                'activation': ['relu', 'tanh'],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }
        }
        
        return param_grids
    
    def train_model(self, model_name, X_train, y_train):
        """
        Train a single model.
        
        Args:
            model_name (str): Name of the model to train
            X_train: Training features
            y_train: Training target
            
        Returns:
            Trained model
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")
        
        print(f"\n→ Training {model_name}...")
        
        model = self.models[model_name]
        model.fit(X_train, y_train)
        
        # Calculate training accuracy
        train_score = model.score(X_train, y_train)
        print(f"  ✓ {model_name} trained successfully")
        print(f"  ✓ Training Accuracy: {train_score:.4f}")
        
        return model
    
    def train_all_models(self, X_train, y_train):
        """
        Train all models.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            dict: Dictionary of trained models
        """
        print("\n" + "="*80)
        print("TRAINING ALL MODELS")
        print("="*80)
        
        trained_models = {}
        
        for model_name in self.models.keys():
            trained_models[model_name] = self.train_model(
                model_name, X_train, y_train
            )
        
        print("\n" + "="*80)
        print("ALL MODELS TRAINED SUCCESSFULLY!")
        print("="*80 + "\n")
        
        return trained_models
    
    def perform_cross_validation(self, model, X_train, y_train, cv=5):
        """
        Perform cross-validation on a model.
        
        Args:
            model: Model to evaluate
            X_train: Training features
            y_train: Training target
            cv (int): Number of cross-validation folds
            
        Returns:
            tuple: (mean_score, std_score)
        """
        scores = cross_val_score(model, X_train, y_train, cv=cv, 
                                scoring='accuracy')
        
        return scores.mean(), scores.std()
    
    def tune_hyperparameters(self, model_name, X_train, y_train, cv=5, 
                            scoring='accuracy', verbose=1):
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            model_name (str): Name of the model to tune
            X_train: Training features
            y_train: Training target
            cv (int): Number of cross-validation folds
            scoring (str): Scoring metric
            verbose (int): Verbosity level
            
        Returns:
            Best model after hyperparameter tuning
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")
        
        print(f"\n→ Tuning hyperparameters for {model_name}...")
        print(f"  This may take a while...")
        
        # Get model and parameter grid
        model = self.models[model_name]
        param_grids = self.get_hyperparameter_grids()
        param_grid = param_grids[model_name]
        
        # Perform GridSearchCV
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            verbose=verbose
        )
        
        grid_search.fit(X_train, y_train)
        
        # Store best model and parameters
        self.best_models[model_name] = grid_search.best_estimator_
        self.best_params[model_name] = grid_search.best_params_
        
        print(f"\n  ✓ Hyperparameter tuning completed for {model_name}")
        print(f"  ✓ Best CV Score: {grid_search.best_score_:.4f}")
        print(f"  ✓ Best Parameters:")
        for param, value in grid_search.best_params_.items():
            print(f"      {param}: {value}")
        
        return grid_search.best_estimator_
    
    def tune_all_models(self, X_train, y_train, cv=5, scoring='accuracy'):
        """
        Tune hyperparameters for all models.
        
        Args:
            X_train: Training features
            y_train: Training target
            cv (int): Number of cross-validation folds
            scoring (str): Scoring metric
            
        Returns:
            dict: Dictionary of best models
        """
        print("\n" + "="*80)
        print("HYPERPARAMETER TUNING FOR ALL MODELS")
        print("="*80)
        print("\nNote: This process may take several minutes...")
        
        for model_name in self.models.keys():
            self.tune_hyperparameters(
                model_name, X_train, y_train, cv, scoring, verbose=0
            )
        
        print("\n" + "="*80)
        print("HYPERPARAMETER TUNING COMPLETED!")
        print("="*80 + "\n")
        
        return self.best_models
    
    def get_best_model(self, X_train, y_train, X_test, y_test):
        """
        Determine the best model based on test accuracy.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Testing features
            y_test: Testing target
            
        Returns:
            tuple: (best_model_name, best_model)
        """
        print("\n→ Determining best model based on test accuracy...")
        
        best_score = 0
        best_model_name = None
        best_model = None
        
        models_to_check = self.best_models if self.best_models else self.models
        
        for name, model in models_to_check.items():
            # Train if not already trained (when using default models)
            if not hasattr(model, 'classes_'):
                model.fit(X_train, y_train)
            
            score = model.score(X_test, y_test)
            
            print(f"  {name}: {score:.4f}")
            
            if score > best_score:
                best_score = score
                best_model_name = name
                best_model = model
        
        print(f"\n  ✓ Best Model: {best_model_name}")
        print(f"  ✓ Best Test Accuracy: {best_score:.4f}")
        
        return best_model_name, best_model


class ModelBuilder:
    """
    High-level class for building and training models.
    """
    
    def __init__(self, random_state=42):
        """
        Initialize the model builder.
        
        Args:
            random_state (int): Random seed for reproducibility
        """
        self.random_state = random_state
        self.model_manager = HeartDiseaseModels(random_state)
        self.trained_models = {}
        self.best_model = None
        self.best_model_name = None
    
    def train_baseline_models(self, X_train, y_train):
        """
        Train all models with default parameters.
        
        Args:
            X_train: Training features
            y_train: Training target
        """
        self.trained_models = self.model_manager.train_all_models(
            X_train, y_train
        )
    
    def optimize_models(self, X_train, y_train, cv=5):
        """
        Optimize all models with hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training target
            cv (int): Number of cross-validation folds
        """
        self.trained_models = self.model_manager.tune_all_models(
            X_train, y_train, cv=cv
        )
    
    def select_best_model(self, X_train, y_train, X_test, y_test):
        """
        Select the best performing model.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Testing features
            y_test: Testing target
        """
        self.best_model_name, self.best_model = \
            self.model_manager.get_best_model(X_train, y_train, X_test, y_test)
    
    def full_pipeline(self, X_train, y_train, X_test, y_test, 
                     tune_hyperparameters=True):
        """
        Complete training pipeline.
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Testing features
            y_test: Testing target
            tune_hyperparameters (bool): Whether to perform hyperparameter tuning
            
        Returns:
            tuple: (best_model, best_model_name, all_models)
        """
        print("\n" + "="*80)
        print("STARTING MODEL TRAINING PIPELINE")
        print("="*80)
        
        if tune_hyperparameters:
            print("\nMode: Hyperparameter Tuning Enabled")
            self.optimize_models(X_train, y_train)
        else:
            print("\nMode: Baseline Training (No Tuning)")
            self.train_baseline_models(X_train, y_train)
        
        self.select_best_model(X_train, y_train, X_test, y_test)
        
        print("\n" + "="*80)
        print("MODEL TRAINING PIPELINE COMPLETED!")
        print("="*80 + "\n")
        
        return self.best_model, self.best_model_name, self.trained_models
