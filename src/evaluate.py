"""
Model Evaluation Module for Heart Disease Prediction.
Comprehensive evaluation metrics and visualization.

Author: Senior ML Engineer
Date: 2024
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from src.utils import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    print_evaluation_metrics,
    compare_models,
    plot_model_comparison
)


class ModelEvaluator:
    """
    Comprehensive model evaluation class.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        self.results = {}
        self.predictions = {}
    
    def evaluate_single_model(self, model, model_name, X_test, y_test):
        """
        Evaluate a single model and return all metrics.
        
        Args:
            model: Trained model
            model_name (str): Name of the model
            X_test: Testing features
            y_test: Testing target
            
        Returns:
            dict: Dictionary containing all evaluation metrics
        """
        print(f"\n{'='*80}")
        print(f"EVALUATING: {model_name}")
        print('='*80)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Get probability predictions if available
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = None
        
        # Store predictions
        self.predictions[model_name] = {
            'y_pred': y_pred,
            'y_prob': y_prob
        }
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='binary'),
            'recall': recall_score(y_test, y_pred, average='binary'),
            'f1_score': f1_score(y_test, y_pred, average='binary')
        }
        
        # Add ROC-AUC if probabilities available
        if y_prob is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_prob)
        
        # Store results
        self.results[model_name] = metrics
        
        # Print detailed metrics
        print(f"\nPerformance Metrics:")
        print("-" * 80)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-Score:  {metrics['f1_score']:.4f}")
        if 'roc_auc' in metrics:
            print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        
        # Classification report
        print(f"\nDetailed Classification Report:")
        print("-" * 80)
        print(classification_report(y_test, y_pred, 
                                   target_names=['No Disease', 'Disease']))
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nConfusion Matrix:")
        print("-" * 80)
        print(f"                 Predicted")
        print(f"                 No    Yes")
        print(f"Actual  No     {cm[0][0]:>4}  {cm[0][1]:>4}")
        print(f"        Yes    {cm[1][0]:>4}  {cm[1][1]:>4}")
        
        print('='*80 + '\n')
        
        return metrics
    
    def evaluate_all_models(self, models_dict, X_test, y_test):
        """
        Evaluate all models and compare their performance.
        
        Args:
            models_dict (dict): Dictionary of trained models
            X_test: Testing features
            y_test: Testing target
            
        Returns:
            pd.DataFrame: Comparison of all models
        """
        print("\n" + "="*80)
        print("EVALUATING ALL MODELS")
        print("="*80)
        
        for model_name, model in models_dict.items():
            self.evaluate_single_model(model, model_name, X_test, y_test)
        
        # Create comparison DataFrame
        comparison_df = compare_models(self.results)
        
        return comparison_df
    
    def visualize_model_performance(self, model, model_name, X_test, y_test, 
                                   save_dir=None):
        """
        Create comprehensive visualizations for a model.
        
        Args:
            model: Trained model
            model_name (str): Name of the model
            X_test: Testing features
            y_test: Testing target
            save_dir (str): Directory to save plots (optional)
        """
        print(f"\n→ Creating visualizations for {model_name}...")
        
        # Get predictions
        if model_name in self.predictions:
            y_pred = self.predictions[model_name]['y_pred']
            y_prob = self.predictions[model_name]['y_prob']
        else:
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # 1. Confusion Matrix
        save_path = f"{save_dir}/{model_name.replace(' ', '_')}_confusion_matrix.png" if save_dir else None
        plot_confusion_matrix(y_test, y_pred, save_path)
        
        # 2. ROC Curve
        if y_prob is not None:
            save_path = f"{save_dir}/{model_name.replace(' ', '_')}_roc_curve.png" if save_dir else None
            plot_roc_curve(y_test, y_prob, save_path)
            
            # 3. Precision-Recall Curve
            save_path = f"{save_dir}/{model_name.replace(' ', '_')}_pr_curve.png" if save_dir else None
            plot_precision_recall_curve(y_test, y_prob, save_path)
        
        print(f"  ✓ Visualizations created for {model_name}")
    
    def visualize_all_models(self, models_dict, X_test, y_test, save_dir=None):
        """
        Create visualizations for all models.
        
        Args:
            models_dict (dict): Dictionary of trained models
            X_test: Testing features
            y_test: Testing target
            save_dir (str): Directory to save plots (optional)
        """
        print("\n" + "="*80)
        print("CREATING VISUALIZATIONS FOR ALL MODELS")
        print("="*80)
        
        for model_name, model in models_dict.items():
            self.visualize_model_performance(
                model, model_name, X_test, y_test, save_dir
            )
        
        # Model comparison plot
        if self.results:
            comparison_df = pd.DataFrame(self.results).T
            save_path = f"{save_dir}/model_comparison.png" if save_dir else None
            plot_model_comparison(comparison_df, save_path)
        
        print("\n" + "="*80)
        print("ALL VISUALIZATIONS CREATED!")
        print("="*80 + "\n")
    
    def get_best_model_summary(self):
        """
        Get summary of the best performing model.
        
        Returns:
            tuple: (best_model_name, best_metrics)
        """
        if not self.results:
            print("✗ No evaluation results available")
            return None, None
        
        # Find best model based on F1-score
        best_model_name = max(self.results.items(), 
                             key=lambda x: x[1]['f1_score'])[0]
        best_metrics = self.results[best_model_name]
        
        print("\n" + "="*80)
        print("BEST MODEL SUMMARY")
        print("="*80)
        print(f"\nBest Model: {best_model_name}")
        print("-" * 80)
        for metric, value in best_metrics.items():
            print(f"{metric.upper():15}: {value:.4f}")
        print("="*80 + "\n")
        
        return best_model_name, best_metrics
    
    def generate_evaluation_report(self, models_dict, X_test, y_test, 
                                  save_path=None):
        """
        Generate comprehensive evaluation report.
        
        Args:
            models_dict (dict): Dictionary of trained models
            X_test: Testing features
            y_test: Testing target
            save_path (str): Path to save report (optional)
            
        Returns:
            dict: Complete evaluation report
        """
        print("\n" + "="*80)
        print("GENERATING COMPREHENSIVE EVALUATION REPORT")
        print("="*80)
        
        # Evaluate all models
        comparison_df = self.evaluate_all_models(models_dict, X_test, y_test)
        
        # Get best model
        best_model_name, best_metrics = self.get_best_model_summary()
        
        # Prepare report
        report = {
            'comparison': comparison_df.to_dict(),
            'best_model': {
                'name': best_model_name,
                'metrics': best_metrics
            },
            'individual_results': self.results
        }
        
        # Save report if path provided
        if save_path:
            import json
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=4)
            print(f"\n✓ Evaluation report saved to: {save_path}")
        
        print("\n" + "="*80)
        print("EVALUATION REPORT GENERATED!")
        print("="*80 + "\n")
        
        return report


def evaluate_model(model, model_name, X_test, y_test, create_plots=True):
    """
    Quick function to evaluate a single model.
    
    Args:
        model: Trained model
        model_name (str): Name of the model
        X_test: Testing features
        y_test: Testing target
        create_plots (bool): Whether to create visualization plots
        
    Returns:
        dict: Evaluation metrics
    """
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate_single_model(model, model_name, X_test, y_test)
    
    if create_plots:
        evaluator.visualize_model_performance(model, model_name, X_test, y_test)
    
    return metrics


def evaluate_multiple_models(models_dict, X_test, y_test, 
                            create_plots=True, save_dir=None):
    """
    Quick function to evaluate multiple models.
    
    Args:
        models_dict (dict): Dictionary of trained models
        X_test: Testing features
        y_test: Testing target
        create_plots (bool): Whether to create visualization plots
        save_dir (str): Directory to save plots (optional)
        
    Returns:
        tuple: (comparison_df, evaluation_report)
    """
    evaluator = ModelEvaluator()
    
    # Evaluate all models
    comparison_df = evaluator.evaluate_all_models(models_dict, X_test, y_test)
    
    # Create visualizations
    if create_plots:
        evaluator.visualize_all_models(models_dict, X_test, y_test, save_dir)
    
    # Get best model summary
    best_model_name, best_metrics = evaluator.get_best_model_summary()
    
    # Prepare report
    report = {
        'comparison': comparison_df,
        'best_model': best_model_name,
        'best_metrics': best_metrics,
        'all_results': evaluator.results
    }
    
    return comparison_df, report
