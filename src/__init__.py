"""
Heart Disease Prediction ML Project

A comprehensive machine learning project for predicting heart disease
using various ML algorithms with complete preprocessing, training,
evaluation, and deployment pipeline.

Author: Senior ML Engineer
Date: 2024
Version: 1.0.0
"""

__version__ = '1.0.0'
__author__ = 'Senior ML Engineer'

from src.data_preprocessing import DataPreprocessor, preprocess_data
from src.model import HeartDiseaseModels, ModelBuilder
from src.evaluate import ModelEvaluator, evaluate_model, evaluate_multiple_models
from src.train import TrainingPipeline, train_heart_disease_model

__all__ = [
    'DataPreprocessor',
    'preprocess_data',
    'HeartDiseaseModels',
    'ModelBuilder',
    'ModelEvaluator',
    'evaluate_model',
    'evaluate_multiple_models',
    'TrainingPipeline',
    'train_heart_disease_model'
]
