"""
Training Module for Heart Disease Prediction.
Orchestrates the complete training workflow.

Author: Senior ML Engineer
Date: 2024
"""

import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from src.data_preprocessing import DataPreprocessor
from src.model import ModelBuilder
from src.evaluate import ModelEvaluator
from src.utils import save_model, create_directory


class TrainingPipeline:
    """
    Complete training pipeline for heart disease prediction.
    """
    
    def __init__(self, data_path, model_dir='models', random_state=42):
        """
        Initialize the training pipeline.
        
        Args:
            data_path (str): Path to the dataset
            model_dir (str): Directory to save models
            random_state (int): Random seed for reproducibility
        """
        self.data_path = data_path
        self.model_dir = model_dir
        self.random_state = random_state
        
        # Initialize components
        self.preprocessor = DataPreprocessor(random_state)
        self.model_builder = ModelBuilder(random_state)
        self.evaluator = ModelEvaluator()
        
        # Create directories
        create_directory(model_dir)
        
        # Training artifacts
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        self.trained_models = None
        self.best_model = None
        self.best_model_name = None
    
    def preprocess_data(self, test_size=0.2):
        """
        Execute data preprocessing pipeline.
        
        Args:
            test_size (float): Proportion of data for testing
        """
        print("\n" + "="*80)
        print("STEP 1: DATA PREPROCESSING")
        print("="*80)
        
        result = self.preprocessor.preprocess_pipeline(
            self.data_path, 
            test_size
        )
        
        if result is None:
            raise ValueError("Data preprocessing failed")
        
        self.X_train, self.X_test, self.y_train, self.y_test, self.feature_names = result
        
        print("✓ Data preprocessing completed successfully!")
    
    def train_models(self, tune_hyperparameters=True):
        """
        Train all models.
        
        Args:
            tune_hyperparameters (bool): Whether to perform hyperparameter tuning
        """
        print("\n" + "="*80)
        print("STEP 2: MODEL TRAINING")
        print("="*80)
        
        self.best_model, self.best_model_name, self.trained_models = \
            self.model_builder.full_pipeline(
                self.X_train, 
                self.y_train, 
                self.X_test, 
                self.y_test,
                tune_hyperparameters
            )
        
        print("✓ Model training completed successfully!")
    
    def evaluate_models(self, create_visualizations=True):
        """
        Evaluate all trained models.
        
        Args:
            create_visualizations (bool): Whether to create plots
        """
        print("\n" + "="*80)
        print("STEP 3: MODEL EVALUATION")
        print("="*80)
        
        # Evaluate all models
        comparison_df = self.evaluator.evaluate_all_models(
            self.trained_models, 
            self.X_test, 
            self.y_test
        )
        
        # Create visualizations
        if create_visualizations:
            viz_dir = os.path.join(self.model_dir, 'visualizations')
            create_directory(viz_dir)
            self.evaluator.visualize_all_models(
                self.trained_models, 
                self.X_test, 
                self.y_test,
                viz_dir
            )
        
        # Get best model summary
        self.evaluator.get_best_model_summary()
        
        print("✓ Model evaluation completed successfully!")
        
        return comparison_df
    
    def save_best_model(self, filename='best_model.pkl'):
        """
        Save the best model to disk.
        
        Args:
            filename (str): Name of the file to save the model
        """
        print("\n" + "="*80)
        print("STEP 4: SAVING BEST MODEL")
        print("="*80)
        
        if self.best_model is None:
            print("✗ No best model found. Please train models first.")
            return
        
        # Save model
        model_path = os.path.join(self.model_dir, filename)
        save_model(self.best_model, model_path)
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model_name,
            'features': self.feature_names,
            'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'test_size': len(self.X_test),
            'train_size': len(self.X_train)
        }
        
        import json
        metadata_path = os.path.join(self.model_dir, 'model_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4)
        
        print(f"✓ Model metadata saved: {metadata_path}")
        print("\n✓ Best model saved successfully!")
    
    def run_complete_pipeline(self, test_size=0.2, tune_hyperparameters=True,
                             create_visualizations=True):
        """
        Execute the complete training pipeline.
        
        Args:
            test_size (float): Proportion of data for testing
            tune_hyperparameters (bool): Whether to perform hyperparameter tuning
            create_visualizations (bool): Whether to create visualization plots
            
        Returns:
            dict: Dictionary containing all pipeline results
        """
        print("\n" + "#"*80)
        print("#" + " "*78 + "#")
        print("#" + " "*20 + "HEART DISEASE PREDICTION ML PIPELINE" + " "*22 + "#")
        print("#" + " "*78 + "#")
        print("#"*80)
        print(f"\nStarting pipeline at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*80)
        
        try:
            # Step 1: Preprocess data
            self.preprocess_data(test_size)
            
            # Step 2: Train models
            self.train_models(tune_hyperparameters)
            
            # Step 3: Evaluate models
            comparison_df = self.evaluate_models(create_visualizations)
            
            # Step 4: Save best model
            self.save_best_model()
            
            # Pipeline summary
            print("\n" + "="*80)
            print("PIPELINE EXECUTION SUMMARY")
            print("="*80)
            print(f"✓ Dataset processed: {len(self.X_train) + len(self.X_test)} samples")
            print(f"✓ Training samples: {len(self.X_train)}")
            print(f"✓ Testing samples: {len(self.X_test)}")
            print(f"✓ Number of features: {len(self.feature_names)}")
            print(f"✓ Models trained: {len(self.trained_models)}")
            print(f"✓ Best model: {self.best_model_name}")
            print("="*80)
            
            print(f"\n✓ Pipeline completed successfully at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("#"*80 + "\n")
            
            # Return results
            return {
                'preprocessor': self.preprocessor,
                'trained_models': self.trained_models,
                'best_model': self.best_model,
                'best_model_name': self.best_model_name,
                'comparison': comparison_df,
                'evaluator': self.evaluator
            }
            
        except Exception as e:
            print(f"\n✗ Pipeline failed with error: {str(e)}")
            import traceback
            traceback.print_exc()
            return None


def train_heart_disease_model(data_path, model_dir='models', 
                              test_size=0.2, tune_hyperparameters=True,
                              random_state=42):
    """
    Convenience function to train heart disease prediction model.
    
    Args:
        data_path (str): Path to the dataset
        model_dir (str): Directory to save models
        test_size (float): Proportion of data for testing
        tune_hyperparameters (bool): Whether to perform hyperparameter tuning
        random_state (int): Random seed for reproducibility
        
    Returns:
        dict: Training pipeline results
    """
    pipeline = TrainingPipeline(data_path, model_dir, random_state)
    results = pipeline.run_complete_pipeline(
        test_size, 
        tune_hyperparameters,
        create_visualizations=True
    )
    
    return results


# Entry point for direct execution
if __name__ == "__main__":
    # Default parameters
    DATA_PATH = "data/heart.csv"
    MODEL_DIR = "models"
    TEST_SIZE = 0.2
    TUNE_HYPERPARAMETERS = True
    RANDOM_STATE = 42
    
    # Check if data file exists
    if not os.path.exists(DATA_PATH):
        print(f"✗ Error: Data file not found at {DATA_PATH}")
        print("Please ensure the heart.csv file is in the data/ directory")
        sys.exit(1)
    
    # Run training pipeline
    results = train_heart_disease_model(
        data_path=DATA_PATH,
        model_dir=MODEL_DIR,
        test_size=TEST_SIZE,
        tune_hyperparameters=TUNE_HYPERPARAMETERS,
        random_state=RANDOM_STATE
    )
    
    if results is not None:
        print("\n✓ Training completed successfully!")
        print(f"✓ Best model saved in: {MODEL_DIR}/best_model.pkl")
    else:
        print("\n✗ Training failed!")
        sys.exit(1)
