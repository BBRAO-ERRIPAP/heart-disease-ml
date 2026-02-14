"""
Main Entry Point for Heart Disease Prediction ML Project.

This script orchestrates the complete machine learning pipeline:
1. Data Preprocessing
2. Model Training
3. Model Evaluation
4. Model Deployment

Author: Senior ML Engineer
Project: Heart Disease Prediction Using Machine Learning
Date: 2024
"""

import os
import sys
import argparse
from datetime import datetime

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import preprocess_data
from src.train import train_heart_disease_model
from src.evaluate import evaluate_multiple_models
from src.utils import load_model, display_header


def main():
    """
    Main function to run the complete ML pipeline.
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='Heart Disease Prediction ML Pipeline'
    )
    parser.add_argument(
        '--data-path', 
        type=str, 
        default='data/heart.csv',
        help='Path to the dataset (default: data/heart.csv)'
    )
    parser.add_argument(
        '--model-dir', 
        type=str, 
        default='models',
        help='Directory to save models (default: models)'
    )
    parser.add_argument(
        '--test-size', 
        type=float, 
        default=0.2,
        help='Test set size (default: 0.2)'
    )
    parser.add_argument(
        '--no-tune', 
        action='store_true',
        help='Skip hyperparameter tuning (faster training)'
    )
    parser.add_argument(
        '--random-state', 
        type=int, 
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--mode', 
        type=str, 
        choices=['train', 'evaluate', 'predict', 'full'],
        default='full',
        help='Execution mode (default: full)'
    )
    
    args = parser.parse_args()
    
    # Display project header
    display_header("Heart Disease Prediction ML Project")
    print(f"Execution Mode: {args.mode.upper()}")
    print(f"Data Path: {args.data_path}")
    print(f"Model Directory: {args.model_dir}")
    print(f"Test Size: {args.test_size}")
    print(f"Hyperparameter Tuning: {not args.no_tune}")
    print(f"Random State: {args.random_state}")
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check if data exists
    if not os.path.exists(args.data_path):
        print(f"\n✗ Error: Data file not found at {args.data_path}")
        print("Please ensure the dataset is in the correct location.")
        sys.exit(1)
    
    # Execute based on mode
    if args.mode == 'full':
        run_full_pipeline(args)
    elif args.mode == 'train':
        run_training_only(args)
    elif args.mode == 'evaluate':
        run_evaluation_only(args)
    elif args.mode == 'predict':
        run_prediction(args)
    
    # End time
    print(f"\n✓ Pipeline completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    display_header("Pipeline Execution Completed Successfully!")


def run_full_pipeline(args):
    """
    Run the complete pipeline: preprocess, train, evaluate, save.
    
    Args:
        args: Command line arguments
    """
    display_header("Running Full Pipeline")
    
    # Run training pipeline
    results = train_heart_disease_model(
        data_path=args.data_path,
        model_dir=args.model_dir,
        test_size=args.test_size,
        tune_hyperparameters=not args.no_tune,
        random_state=args.random_state
    )
    
    if results is None:
        print("✗ Pipeline execution failed!")
        sys.exit(1)
    
    # Display final results
    print("\n" + "="*80)
    print("FINAL RESULTS")
    print("="*80)
    print(f"\nBest Model: {results['best_model_name']}")
    print("\nModel Comparison:")
    print("-" * 80)
    print(results['comparison'].to_string())
    print("="*80)
    
    print(f"\n✓ Model saved at: {args.model_dir}/best_model.pkl")
    print(f"✓ Visualizations saved at: {args.model_dir}/visualizations/")


def run_training_only(args):
    """
    Run only the training phase.
    
    Args:
        args: Command line arguments
    """
    display_header("Training Mode")
    
    results = train_heart_disease_model(
        data_path=args.data_path,
        model_dir=args.model_dir,
        test_size=args.test_size,
        tune_hyperparameters=not args.no_tune,
        random_state=args.random_state
    )
    
    if results:
        print(f"\n✓ Training completed!")
        print(f"✓ Best Model: {results['best_model_name']}")
        print(f"✓ Model saved at: {args.model_dir}/best_model.pkl")


def run_evaluation_only(args):
    """
    Run only model evaluation on pre-trained models.
    
    Args:
        args: Command line arguments
    """
    display_header("Evaluation Mode")
    
    model_path = os.path.join(args.model_dir, 'best_model.pkl')
    
    if not os.path.exists(model_path):
        print(f"✗ Error: No trained model found at {model_path}")
        print("Please train a model first using '--mode train' or '--mode full'")
        sys.exit(1)
    
    # Load model
    model = load_model(model_path)
    
    # Load and preprocess data
    from src.data_preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor(args.random_state)
    X_train, X_test, y_train, y_test, feature_names = preprocessor.preprocess_pipeline(
        args.data_path, args.test_size
    )
    
    # Evaluate
    from src.evaluate import evaluate_model
    metrics = evaluate_model(model, 'Loaded Model', X_test, y_test, create_plots=True)
    
    print("\n✓ Evaluation completed!")


def run_prediction(args):
    """
    Run prediction on new data using trained model.
    
    Args:
        args: Command line arguments
    """
    display_header("Prediction Mode")
    
    model_path = os.path.join(args.model_dir, 'best_model.pkl')
    
    if not os.path.exists(model_path):
        print(f"✗ Error: No trained model found at {model_path}")
        print("Please train a model first using '--mode train' or '--mode full'")
        sys.exit(1)
    
    # Load model
    model = load_model(model_path)
    
    print("\n" + "="*80)
    print("PREDICTION INTERFACE")
    print("="*80)
    print("\nThis is a demo interface for making predictions.")
    print("For a full interactive web interface, run the Streamlit app:")
    print("  streamlit run app/app.py")
    print("="*80 + "\n")
    
    # Load metadata to get feature names
    import json
    metadata_path = os.path.join(args.model_dir, 'model_metadata.json')
    
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        print(f"Model: {metadata['model_name']}")
        print(f"Training Date: {metadata['training_date']}")
        print(f"Features: {len(metadata['features'])}")
    
    print("\n✓ Model loaded successfully!")
    print("Use the Streamlit app for interactive predictions.")


def demo_prediction():
    """
    Demo function showing how to use the trained model for prediction.
    """
    import numpy as np
    from src.utils import load_model
    
    # Load the best model
    model = load_model('models/best_model.pkl')
    
    if model is None:
        print("Please train a model first!")
        return
    
    # Example patient data (13 features - typical heart disease dataset)
    # [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
    sample_patient = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])
    
    # Make prediction
    prediction = model.predict(sample_patient)
    probability = model.predict_proba(sample_patient)[0] if hasattr(model, 'predict_proba') else None
    
    print("\n" + "="*80)
    print("SAMPLE PREDICTION")
    print("="*80)
    print(f"\nPrediction: {'Heart Disease' if prediction[0] == 1 else 'No Heart Disease'}")
    if probability is not None:
        print(f"Confidence: {max(probability)*100:.2f}%")
        print(f"Probabilities: No Disease={probability[0]:.4f}, Disease={probability[1]:.4f}")
    print("="*80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✗ Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
