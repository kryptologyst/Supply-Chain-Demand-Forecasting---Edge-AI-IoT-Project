#!/usr/bin/env python3
"""
Main training and evaluation script for Supply Chain Demand Forecasting.

This script demonstrates the complete pipeline from data generation
to model training, compression, and edge deployment evaluation.
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from models.demand_forecasting import (
    DemandForecastingBaseline,
    DemandForecastingDNN,
    EdgeOptimizedDNN,
    TensorFlowDemandForecaster,
    create_synthetic_demand_data
)
from utils.seeding import set_deterministic_seeds, get_device
from utils.compression import ModelCompressor, calculate_model_size, benchmark_inference_speed
from utils.evaluation import ModelEvaluator, EdgeBenchmarkSuite
from export.model_export import ModelDeploymentManager
from pipelines.data_pipeline import DataPreprocessor, DataPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_baseline_models(X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, object]:
    """
    Train baseline models for comparison.
    
    Args:
        X_train: Training features
        y_train: Training targets
        
    Returns:
        Dictionary of trained baseline models
    """
    logger.info("Training baseline models...")
    
    models = {}
    
    # Random Forest
    rf_model = DemandForecastingBaseline(
        model_type="random_forest",
        random_state=42,
        n_estimators=100,
        max_depth=10
    )
    rf_model.fit(X_train, y_train)
    models["random_forest"] = rf_model
    
    # Linear Regression
    lr_model = DemandForecastingBaseline(
        model_type="linear",
        random_state=42
    )
    lr_model.fit(X_train, y_train)
    models["linear_regression"] = lr_model
    
    logger.info("Baseline models trained successfully")
    return models


def train_pytorch_models(X_train: np.ndarray, y_train: np.ndarray, device: torch.device) -> Dict[str, nn.Module]:
    """
    Train PyTorch models.
    
    Args:
        X_train: Training features
        y_train: Training targets
        device: PyTorch device
        
    Returns:
        Dictionary of trained PyTorch models
    """
    logger.info("Training PyTorch models...")
    
    models = {}
    
    # Convert to PyTorch tensors
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    
    # Baseline DNN
    baseline_dnn = DemandForecastingDNN(
        input_dim=X_train.shape[1],
        hidden_dims=[64, 32],
        dropout_rate=0.1
    ).to(device)
    
    optimizer = optim.Adam(baseline_dnn.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # Training loop
    baseline_dnn.train()
    for epoch in range(100):
        optimizer.zero_grad()
        outputs = baseline_dnn(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            logger.info(f"Epoch {epoch}, Loss: {loss.item():.4f}")
    
    models["pytorch_baseline"] = baseline_dnn
    
    # Edge-optimized DNN
    edge_dnn = EdgeOptimizedDNN(
        input_dim=X_train.shape[1],
        hidden_dim=16,
        dropout_rate=0.1
    ).to(device)
    
    optimizer = optim.Adam(edge_dnn.parameters(), lr=0.001)
    
    # Training loop
    edge_dnn.train()
    for epoch in range(100):
        optimizer.zero_grad()
        outputs = edge_dnn(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            logger.info(f"Edge DNN Epoch {epoch}, Loss: {loss.item():.4f}")
    
    models["pytorch_edge"] = edge_dnn
    
    logger.info("PyTorch models trained successfully")
    return models


def train_tensorflow_models(X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, keras.Model]:
    """
    Train TensorFlow models.
    
    Args:
        X_train: Training features
        y_train: Training targets
        
    Returns:
        Dictionary of trained TensorFlow models
    """
    logger.info("Training TensorFlow models...")
    
    models = {}
    
    # Baseline TensorFlow model
    tf_baseline = TensorFlowDemandForecaster(
        input_shape=(X_train.shape[1],),
        hidden_units=[64, 32],
        dropout_rate=0.1,
        learning_rate=0.001,
        random_seed=42
    )
    
    tf_baseline.fit(X_train, y_train, epochs=100, batch_size=32, verbose=0)
    models["tensorflow_baseline"] = tf_baseline.model
    
    # Edge-optimized TensorFlow model
    tf_edge = TensorFlowDemandForecaster(
        input_shape=(X_train.shape[1],),
        hidden_units=[16, 8],
        dropout_rate=0.1,
        learning_rate=0.001,
        random_seed=42
    )
    
    tf_edge.fit(X_train, y_train, epochs=100, batch_size=32, verbose=0)
    models["tensorflow_edge"] = tf_edge.model
    
    logger.info("TensorFlow models trained successfully")
    return models


def evaluate_models(
    models: Dict[str, object],
    X_test: np.ndarray,
    y_test: np.ndarray,
    input_shape: Tuple[int, ...]
) -> Dict[str, Dict]:
    """
    Evaluate all models comprehensively.
    
    Args:
        models: Dictionary of trained models
        X_test: Test features
        y_test: Test targets
        input_shape: Input tensor shape
        
    Returns:
        Dictionary with evaluation results
    """
    logger.info("Evaluating models...")
    
    evaluator = ModelEvaluator()
    benchmark_suite = EdgeBenchmarkSuite()
    
    # Get predictions for all models
    predictions = {}
    for model_name, model in models.items():
        if hasattr(model, 'predict'):
            # TensorFlow/Keras or sklearn models
            predictions[model_name] = model.predict(X_test)
        elif hasattr(model, 'forward'):
            # PyTorch models
            model.eval()
            with torch.no_grad():
                X_test_tensor = torch.FloatTensor(X_test)
                pred = model(X_test_tensor).numpy()
                predictions[model_name] = pred
    
    # Evaluate accuracy
    accuracy_results = {}
    for model_name, y_pred in predictions.items():
        metrics = evaluator.evaluate_accuracy(y_test, y_pred, model_name)
        accuracy_results[model_name] = metrics
    
    # Evaluate performance
    performance_results = {}
    for model_name, model in models.items():
        try:
            metrics = evaluator.evaluate_edge_performance(
                model, input_shape, model_name
            )
            performance_results[model_name] = metrics
        except Exception as e:
            logger.warning(f"Could not evaluate performance for {model_name}: {e}")
            performance_results[model_name] = {"error": str(e)}
    
    # Create leaderboard
    leaderboard = benchmark_suite.create_leaderboard()
    
    logger.info("Model evaluation completed")
    
    return {
        "accuracy": accuracy_results,
        "performance": performance_results,
        "leaderboard": leaderboard
    }


def compress_and_deploy_models(models: Dict[str, object], input_shape: Tuple[int, ...]) -> Dict[str, str]:
    """
    Compress models and deploy to edge platforms.
    
    Args:
        models: Dictionary of trained models
        input_shape: Input tensor shape
        
    Returns:
        Dictionary mapping models to deployment paths
    """
    logger.info("Compressing and deploying models...")
    
    deployment_manager = ModelDeploymentManager()
    deployed_models = {}
    
    for model_name, model in models.items():
        try:
            # Deploy model to multiple platforms
            deployment_paths = deployment_manager.deploy_model(
                model=model,
                model_name=model_name,
                input_shape=input_shape,
                target_platforms=["tflite", "onnx"]
            )
            
            deployed_models[model_name] = deployment_paths
            
            logger.info(f"Deployed {model_name} to platforms: {list(deployment_paths.keys())}")
            
        except Exception as e:
            logger.error(f"Failed to deploy {model_name}: {e}")
            deployed_models[model_name] = {"error": str(e)}
    
    return deployed_models


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Supply Chain Demand Forecasting Training")
    parser.add_argument("--data-size", type=int, default=1000, help="Size of synthetic dataset")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set size ratio")
    parser.add_argument("--random-seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")
    parser.add_argument("--device", type=str, default="auto", help="Device (cpu/cuda/auto)")
    
    args = parser.parse_args()
    
    # Set random seeds
    set_deterministic_seeds(args.random_seed)
    
    # Configure device
    if args.device == "auto":
        device = get_device()
    else:
        device = torch.device(args.device)
    
    logger.info(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Generate synthetic data
    logger.info("Generating synthetic demand data...")
    X, y = create_synthetic_demand_data(
        n_samples=args.data_size,
        random_seed=args.random_seed
    )
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_seed
    )
    
    logger.info(f"Data split: {X_train.shape[0]} train, {X_test.shape[0]} test")
    
    # Train models
    baseline_models = train_baseline_models(X_train, y_train)
    pytorch_models = train_pytorch_models(X_train, y_train, device)
    tensorflow_models = train_tensorflow_models(X_train, y_train)
    
    # Combine all models
    all_models = {**baseline_models, **pytorch_models, **tensorflow_models}
    
    # Evaluate models
    evaluation_results = evaluate_models(
        all_models, X_test, y_test, input_shape=(X.shape[1],)
    )
    
    # Save evaluation results
    evaluation_results["leaderboard"].to_csv(
        output_dir / "model_leaderboard.csv", index=False
    )
    
    # Compress and deploy models
    deployed_models = compress_and_deploy_models(all_models, input_shape=(X.shape[1],))
    
    # Save deployment results
    import json
    with open(output_dir / "deployment_results.json", 'w') as f:
        json.dump(deployed_models, f, indent=2, default=str)
    
    # Print summary
    logger.info("=" * 60)
    logger.info("TRAINING AND EVALUATION SUMMARY")
    logger.info("=" * 60)
    
    logger.info(f"Models trained: {len(all_models)}")
    logger.info(f"Test samples: {X_test.shape[0]}")
    logger.info(f"Input features: {X.shape[1]}")
    
    logger.info("\nModel Performance (MAE):")
    for model_name, metrics in evaluation_results["accuracy"].items():
        mae = metrics.get("mae", "N/A")
        logger.info(f"  {model_name}: {mae:.2f}")
    
    logger.info(f"\nResults saved to: {output_dir}")
    logger.info("Training and evaluation completed successfully!")


if __name__ == "__main__":
    main()
