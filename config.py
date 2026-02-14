"""
Configuration file for Heart Disease Prediction project.
Contains all configurable parameters and settings.

Author: Senior ML Engineer
Date: 2024
"""

import os

# ============================================================================
# PROJECT PATHS
# ============================================================================

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
DATA_PATH = os.path.join(DATA_DIR, 'heart.csv')

# Model paths
MODEL_DIR = os.path.join(BASE_DIR, 'models')
BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.pkl')
MODEL_METADATA_PATH = os.path.join(MODEL_DIR, 'model_metadata.json')

# Visualization paths
VIZ_DIR = os.path.join(MODEL_DIR, 'visualizations')

# Logs
LOG_DIR = os.path.join(BASE_DIR, 'logs')


# ============================================================================
# DATA PREPROCESSING
# ============================================================================

# Train-test split
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2  # For validation set if needed

# Random state for reproducibility
RANDOM_STATE = 42

# Missing value strategy
IMPUTATION_STRATEGY = 'median'  # Options: 'mean', 'median', 'most_frequent'

# Feature scaling
SCALER_TYPE = 'standard'  # Options: 'standard', 'minmax', 'robust'

# Target column
TARGET_COLUMN = 'target'


# ============================================================================
# MODEL PARAMETERS
# ============================================================================

# Cross-validation
CV_FOLDS = 5

# Scoring metric for model selection
SCORING_METRIC = 'accuracy'  # Options: 'accuracy', 'f1', 'roc_auc', 'precision', 'recall'

# Hyperparameter tuning
ENABLE_HYPERPARAMETER_TUNING = True
GRID_SEARCH_CV_JOBS = -1  # Use all available cores

# Model-specific parameters

# Logistic Regression
LOGISTIC_REGRESSION_PARAMS = {
    'default': {
        'max_iter': 1000,
        'random_state': RANDOM_STATE
    },
    'grid_search': {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],
        'solver': ['lbfgs', 'liblinear']
    }
}

# Decision Tree
DECISION_TREE_PARAMS = {
    'default': {
        'random_state': RANDOM_STATE
    },
    'grid_search': {
        'max_depth': [3, 5, 7, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'criterion': ['gini', 'entropy']
    }
}

# Random Forest
RANDOM_FOREST_PARAMS = {
    'default': {
        'n_estimators': 100,
        'random_state': RANDOM_STATE,
        'n_jobs': -1
    },
    'grid_search': {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }
}

# Neural Network
NEURAL_NETWORK_PARAMS = {
    'default': {
        'max_iter': 1000,
        'random_state': RANDOM_STATE,
        'early_stopping': True
    },
    'grid_search': {
        'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
        'activation': ['relu', 'tanh'],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate': ['constant', 'adaptive']
    }
}


# ============================================================================
# EVALUATION
# ============================================================================

# Metrics to compute
EVALUATION_METRICS = [
    'accuracy',
    'precision',
    'recall',
    'f1_score',
    'roc_auc'
]

# Visualization settings
PLOT_DPI = 300
PLOT_FORMAT = 'png'
FIGURE_SIZE = (10, 8)

# Feature importance
TOP_N_FEATURES = 10  # Number of top features to display


# ============================================================================
# STREAMLIT APP
# ============================================================================

# App settings
APP_TITLE = "Heart Disease Prediction System"
APP_ICON = "❤️"

# Default input values
DEFAULT_AGE = 50
DEFAULT_SEX = 1
DEFAULT_CP = 0
DEFAULT_TRESTBPS = 120
DEFAULT_CHOL = 200
DEFAULT_FBS = 0
DEFAULT_RESTECG = 0
DEFAULT_THALACH = 150
DEFAULT_EXANG = 0
DEFAULT_OLDPEAK = 1.0
DEFAULT_SLOPE = 0
DEFAULT_CA = 0
DEFAULT_THAL = 0


# ============================================================================
# LOGGING
# ============================================================================

# Logging configuration
LOG_LEVEL = 'INFO'  # Options: 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_FILE = os.path.join(LOG_DIR, 'heart_disease_ml.log')


# ============================================================================
# DATASET INFORMATION
# ============================================================================

# Feature descriptions
FEATURE_DESCRIPTIONS = {
    'age': 'Age of the patient (years)',
    'sex': 'Gender (1 = male, 0 = female)',
    'cp': 'Chest pain type (0-3)',
    'trestbps': 'Resting blood pressure (mm Hg)',
    'chol': 'Serum cholesterol (mg/dl)',
    'fbs': 'Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)',
    'restecg': 'Resting electrocardiographic results (0-2)',
    'thalach': 'Maximum heart rate achieved',
    'exang': 'Exercise induced angina (1 = yes, 0 = no)',
    'oldpeak': 'ST depression induced by exercise',
    'slope': 'Slope of the peak exercise ST segment (0-2)',
    'ca': 'Number of major vessels colored by fluoroscopy (0-3)',
    'thal': 'Thalassemia (0-3)',
    'target': 'Heart disease presence (0 = no, 1 = yes)'
}

# Feature ranges
FEATURE_RANGES = {
    'age': (1, 120),
    'sex': (0, 1),
    'cp': (0, 3),
    'trestbps': (80, 200),
    'chol': (100, 600),
    'fbs': (0, 1),
    'restecg': (0, 2),
    'thalach': (60, 220),
    'exang': (0, 1),
    'oldpeak': (0.0, 10.0),
    'slope': (0, 2),
    'ca': (0, 3),
    'thal': (0, 3)
}


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def create_directories():
    """Create necessary directories if they don't exist."""
    directories = [DATA_DIR, MODEL_DIR, VIZ_DIR, LOG_DIR]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✓ All directories created/verified")


def get_config_summary():
    """Get a summary of current configuration."""
    summary = {
        'Project Paths': {
            'Base Directory': BASE_DIR,
            'Data Directory': DATA_DIR,
            'Model Directory': MODEL_DIR,
        },
        'Data Settings': {
            'Test Size': TEST_SIZE,
            'Random State': RANDOM_STATE,
            'Target Column': TARGET_COLUMN,
        },
        'Model Settings': {
            'CV Folds': CV_FOLDS,
            'Scoring Metric': SCORING_METRIC,
            'Hyperparameter Tuning': ENABLE_HYPERPARAMETER_TUNING,
        },
        'Evaluation Settings': {
            'Metrics': EVALUATION_METRICS,
            'Top N Features': TOP_N_FEATURES,
        }
    }
    return summary


if __name__ == "__main__":
    # Display configuration summary
    print("="*80)
    print("CONFIGURATION SUMMARY")
    print("="*80)
    
    summary = get_config_summary()
    for section, settings in summary.items():
        print(f"\n{section}:")
        print("-" * 80)
        for key, value in settings.items():
            print(f"  {key}: {value}")
    
    print("\n" + "="*80)
    
    # Create directories
    create_directories()
