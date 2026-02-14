"""
Utility functions for the Heart Disease Prediction project.
Author: Senior ML Engineer
Date: 2024
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, 
    classification_report, 
    roc_curve, 
    auc,
    precision_recall_curve
)


def create_directory(directory_path):
    """
    Create directory if it doesn't exist.
    
    Args:
        directory_path (str): Path to the directory
    """
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"✓ Directory created: {directory_path}")
    else:
        print(f"✓ Directory already exists: {directory_path}")


def save_model(model, filepath):
    """
    Save trained model to disk using pickle.
    
    Args:
        model: Trained sklearn model
        filepath (str): Path where model will be saved
    """
    try:
        with open(filepath, 'wb') as f:
            pickle.dump(model, f)
        print(f"✓ Model saved successfully: {filepath}")
    except Exception as e:
        print(f"✗ Error saving model: {str(e)}")


def load_model(filepath):
    """
    Load trained model from disk.
    
    Args:
        filepath (str): Path to the saved model
        
    Returns:
        Loaded model object
    """
    try:
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        print(f"✓ Model loaded successfully: {filepath}")
        return model
    except Exception as e:
        print(f"✗ Error loading model: {str(e)}")
        return None


def save_results(results, filepath):
    """
    Save evaluation results to JSON file.
    
    Args:
        results (dict): Dictionary containing evaluation metrics
        filepath (str): Path where results will be saved
    """
    try:
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"✓ Results saved successfully: {filepath}")
    except Exception as e:
        print(f"✗ Error saving results: {str(e)}")


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path (str): Path to save the plot (optional)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix saved: {save_path}")
    
    plt.show()


def plot_roc_curve(y_true, y_prob, save_path=None):
    """
    Plot ROC curve.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        save_path (str): Path to save the plot (optional)
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', 
              fontsize=16, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ ROC curve saved: {save_path}")
    
    plt.show()


def plot_precision_recall_curve(y_true, y_prob, save_path=None):
    """
    Plot Precision-Recall curve.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        save_path (str): Path to save the plot (optional)
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Precision-Recall curve saved: {save_path}")
    
    plt.show()


def plot_feature_importance(model, feature_names, top_n=10, save_path=None):
    """
    Plot feature importance for tree-based models.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names (list): List of feature names
        top_n (int): Number of top features to display
        save_path (str): Path to save the plot (optional)
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=(10, 6))
        plt.bar(range(top_n), importances[indices], color='steelblue')
        plt.xticks(range(top_n), [feature_names[i] for i in indices], 
                   rotation=45, ha='right')
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Importance Score', fontsize=12)
        plt.title(f'Top {top_n} Feature Importances', 
                  fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Feature importance plot saved: {save_path}")
        
        plt.show()
    else:
        print("✗ Model doesn't have feature_importances_ attribute")


def print_evaluation_metrics(y_true, y_pred, y_prob=None):
    """
    Print comprehensive evaluation metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional)
    """
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    
    # Classification Report
    print("\nClassification Report:")
    print("-" * 60)
    print(classification_report(y_true, y_pred, 
                                target_names=['No Disease', 'Disease']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print("-" * 60)
    print(f"True Negatives:  {cm[0][0]:>5}")
    print(f"False Positives: {cm[0][1]:>5}")
    print(f"False Negatives: {cm[1][0]:>5}")
    print(f"True Positives:  {cm[1][1]:>5}")
    
    # ROC-AUC Score
    if y_prob is not None:
        from sklearn.metrics import roc_auc_score
        roc_auc = roc_auc_score(y_true, y_prob)
        print(f"\nROC-AUC Score: {roc_auc:.4f}")
    
    print("="*60 + "\n")


def compare_models(results_dict):
    """
    Compare multiple models and display results in a table.
    
    Args:
        results_dict (dict): Dictionary with model names as keys and metrics as values
    """
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results_dict).T
    comparison_df = comparison_df.round(4)
    
    # Sort by accuracy (or any preferred metric)
    comparison_df = comparison_df.sort_values('accuracy', ascending=False)
    
    print(comparison_df.to_string())
    print("="*80 + "\n")
    
    return comparison_df


def plot_model_comparison(comparison_df, save_path=None):
    """
    Plot comparison of different models.
    
    Args:
        comparison_df (DataFrame): DataFrame containing model comparison metrics
        save_path (str): Path to save the plot (optional)
    """
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    
    for idx, metric in enumerate(metrics):
        if metric in comparison_df.columns:
            comparison_df[metric].plot(kind='barh', ax=axes[idx], 
                                       color='steelblue')
            axes[idx].set_xlabel('Score', fontsize=10)
            axes[idx].set_title(metric.replace('_', ' ').title(), 
                               fontsize=12, fontweight='bold')
            axes[idx].set_xlim([0, 1])
            axes[idx].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Model comparison plot saved: {save_path}")
    
    plt.show()


def display_header(text):
    """
    Display formatted section header.
    
    Args:
        text (str): Header text
    """
    print("\n" + "="*80)
    print(f" {text.upper()}")
    print("="*80 + "\n")
