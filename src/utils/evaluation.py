"""
Evaluation metrics and benchmarking for supply chain demand forecasting.

Provides comprehensive evaluation including accuracy metrics,
edge performance metrics, and robustness testing.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation for demand forecasting.
    """
    
    def __init__(self):
        """Initialize evaluator."""
        self.results = {}
        
    def evaluate_accuracy(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "model"
    ) -> Dict[str, float]:
        """
        Evaluate model accuracy metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name: Name of the model
            
        Returns:
            Dictionary of accuracy metrics
        """
        metrics = {
            "mae": mean_absolute_error(y_true, y_pred),
            "mse": mean_squared_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "r2": r2_score(y_true, y_pred),
            "mape": mean_absolute_percentage_error(y_true, y_pred),
            "mape_clipped": self._calculate_clipped_mape(y_true, y_pred)
        }
        
        # Additional custom metrics
        metrics.update({
            "bias": np.mean(y_pred - y_true),
            "variance": np.var(y_pred - y_true),
            "max_error": np.max(np.abs(y_pred - y_true)),
            "mean_error": np.mean(y_pred - y_true)
        })
        
        self.results[model_name] = metrics
        logger.info(f"Evaluated {model_name}: MAE={metrics['mae']:.2f}, R²={metrics['r2']:.3f}")
        
        return metrics
    
    def _calculate_clipped_mape(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        clip_threshold: float = 0.1
    ) -> float:
        """
        Calculate MAPE with clipping to handle near-zero values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            clip_threshold: Minimum threshold for clipping
            
        Returns:
            Clipped MAPE value
        """
        # Clip small values to avoid division by zero
        y_true_clipped = np.maximum(np.abs(y_true), clip_threshold)
        return np.mean(np.abs((y_true - y_pred) / y_true_clipped)) * 100
    
    def evaluate_edge_performance(
        self,
        model: Union[object, str],
        input_shape: Tuple[int, ...],
        model_name: str = "model",
        num_runs: int = 100
    ) -> Dict[str, float]:
        """
        Evaluate edge performance metrics.
        
        Args:
            model: Model object or path to model file
            input_shape: Input tensor shape
            model_name: Name of the model
            num_runs: Number of benchmark runs
            
        Returns:
            Dictionary of performance metrics
        """
        # Generate dummy input
        dummy_input = np.random.randn(1, *input_shape).astype(np.float32)
        
        # Benchmark inference time
        times = []
        memory_usage = []
        
        for _ in range(num_runs):
            start_time = time.time()
            
            if hasattr(model, 'predict'):
                # TensorFlow/Keras model
                _ = model.predict(dummy_input, verbose=0)
            elif hasattr(model, 'forward'):
                # PyTorch model
                import torch
                model.eval()
                with torch.no_grad():
                    _ = model(torch.from_numpy(dummy_input))
            else:
                # Assume it's a model path for edge runtime
                logger.warning("Model performance evaluation not implemented for this model type")
                break
            
            end_time = time.time()
            times.append(end_time - start_time)
            
            # Estimate memory usage (simplified)
            memory_usage.append(dummy_input.nbytes / 1024)  # KB
        
        if times:
            performance_metrics = {
                "mean_inference_time_ms": np.mean(times) * 1000,
                "std_inference_time_ms": np.std(times) * 1000,
                "min_inference_time_ms": np.min(times) * 1000,
                "max_inference_time_ms": np.max(times) * 1000,
                "p95_inference_time_ms": np.percentile(times, 95) * 1000,
                "fps": 1.0 / np.mean(times),
                "mean_memory_usage_kb": np.mean(memory_usage),
                "max_memory_usage_kb": np.max(memory_usage)
            }
            
            self.results[f"{model_name}_performance"] = performance_metrics
            logger.info(f"Benchmarked {model_name}: {performance_metrics['mean_inference_time_ms']:.2f}ms, {performance_metrics['fps']:.1f} FPS")
            
            return performance_metrics
        else:
            return {"error": "Could not benchmark model"}
    
    def evaluate_robustness(
        self,
        model: object,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "model",
        noise_levels: List[float] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate model robustness to noise and perturbations.
        
        Args:
            model: Model to evaluate
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            noise_levels: List of noise levels to test
            
        Returns:
            Dictionary of robustness results
        """
        if noise_levels is None:
            noise_levels = [0.0, 0.05, 0.1, 0.2, 0.5]
        
        robustness_results = {}
        
        for noise_level in noise_levels:
            # Add noise to test data
            X_noisy = X_test + np.random.normal(0, noise_level, X_test.shape)
            
            # Make predictions
            if hasattr(model, 'predict'):
                y_pred = model.predict(X_noisy)
            else:
                logger.warning("Model robustness evaluation not implemented for this model type")
                break
            
            # Calculate metrics
            metrics = {
                "mae": mean_absolute_error(y_test, y_pred),
                "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
                "r2": r2_score(y_test, y_pred)
            }
            
            robustness_results[f"noise_{noise_level}"] = metrics
        
        self.results[f"{model_name}_robustness"] = robustness_results
        logger.info(f"Evaluated robustness for {model_name} across {len(noise_levels)} noise levels")
        
        return robustness_results
    
    def create_performance_report(
        self,
        save_path: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Create a comprehensive performance report.
        
        Args:
            save_path: Path to save the report
            
        Returns:
            DataFrame with performance metrics
        """
        report_data = []
        
        for model_name, metrics in self.results.items():
            row = {"model": model_name}
            row.update(metrics)
            report_data.append(row)
        
        report_df = pd.DataFrame(report_data)
        
        if save_path:
            report_df.to_csv(save_path, index=False)
            logger.info(f"Performance report saved to {save_path}")
        
        return report_df
    
    def plot_performance_comparison(
        self,
        metrics: List[str] = None,
        save_path: Optional[str] = None
    ):
        """
        Create performance comparison plots.
        
        Args:
            metrics: List of metrics to plot
            save_path: Path to save the plot
        """
        if metrics is None:
            metrics = ["mae", "rmse", "r2", "mean_inference_time_ms"]
        
        # Filter results for plotting
        plot_data = []
        for model_name, model_metrics in self.results.items():
            if isinstance(model_metrics, dict) and not any(
                key.startswith("noise_") for key in model_metrics.keys()
            ):
                row = {"model": model_name}
                for metric in metrics:
                    if metric in model_metrics:
                        row[metric] = model_metrics[metric]
                plot_data.append(row)
        
        if not plot_data:
            logger.warning("No data available for plotting")
            return
        
        plot_df = pd.DataFrame(plot_data)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle("Model Performance Comparison", fontsize=16)
        
        # Plot each metric
        for i, metric in enumerate(metrics[:4]):
            ax = axes[i // 2, i % 2]
            
            if metric in plot_df.columns:
                plot_df.plot(x="model", y=metric, kind="bar", ax=ax, legend=False)
                ax.set_title(f"{metric.upper()}")
                ax.set_xlabel("Model")
                ax.set_ylabel(metric)
                ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Performance plot saved to {save_path}")
        
        plt.show()


class EdgeBenchmarkSuite:
    """
    Comprehensive benchmark suite for edge AI models.
    """
    
    def __init__(self):
        """Initialize benchmark suite."""
        self.benchmark_results = {}
        
    def run_comprehensive_benchmark(
        self,
        models: Dict[str, object],
        test_data: Tuple[np.ndarray, np.ndarray],
        input_shape: Tuple[int, ...]
    ) -> Dict[str, Dict[str, Union[float, Dict]]]:
        """
        Run comprehensive benchmark on multiple models.
        
        Args:
            models: Dictionary of model names to model objects
            test_data: Tuple of (X_test, y_test)
            input_shape: Input tensor shape
            
        Returns:
            Dictionary with comprehensive benchmark results
        """
        X_test, y_test = test_data
        evaluator = ModelEvaluator()
        
        for model_name, model in models.items():
            logger.info(f"Benchmarking {model_name}")
            
            # Accuracy evaluation
            y_pred = self._get_predictions(model, X_test)
            accuracy_metrics = evaluator.evaluate_accuracy(y_test, y_pred, model_name)
            
            # Performance evaluation
            performance_metrics = evaluator.evaluate_edge_performance(
                model, input_shape, model_name
            )
            
            # Robustness evaluation
            robustness_metrics = evaluator.evaluate_robustness(
                model, X_test, y_test, model_name
            )
            
            # Compile results
            self.benchmark_results[model_name] = {
                "accuracy": accuracy_metrics,
                "performance": performance_metrics,
                "robustness": robustness_metrics
            }
        
        return self.benchmark_results
    
    def _get_predictions(self, model: object, X: np.ndarray) -> np.ndarray:
        """
        Get predictions from model.
        
        Args:
            model: Model object
            X: Input features
            
        Returns:
            Predictions
        """
        if hasattr(model, 'predict'):
            return model.predict(X)
        elif hasattr(model, 'forward'):
            import torch
            model.eval()
            with torch.no_grad():
                return model(torch.from_numpy(X)).numpy()
        else:
            raise ValueError("Cannot get predictions from this model type")
    
    def create_leaderboard(
        self,
        primary_metric: str = "mae",
        performance_weight: float = 0.3
    ) -> pd.DataFrame:
        """
        Create a model leaderboard.
        
        Args:
            primary_metric: Primary metric for ranking
            performance_weight: Weight for performance metrics
            
        Returns:
            DataFrame with model rankings
        """
        leaderboard_data = []
        
        for model_name, results in self.benchmark_results.items():
            row = {"model": model_name}
            
            # Accuracy metrics
            if "accuracy" in results:
                row.update(results["accuracy"])
            
            # Performance metrics
            if "performance" in results:
                row.update({f"perf_{k}": v for k, v in results["performance"].items()})
            
            # Composite score
            if primary_metric in row and f"perf_mean_inference_time_ms" in row:
                # Normalize metrics (lower is better for MAE, RMSE, inference time)
                accuracy_score = 1.0 / (1.0 + row[primary_metric])
                performance_score = 1.0 / (1.0 + row[f"perf_mean_inference_time_ms"] / 1000)
                
                composite_score = (1 - performance_weight) * accuracy_score + performance_weight * performance_score
                row["composite_score"] = composite_score
            
            leaderboard_data.append(row)
        
        leaderboard_df = pd.DataFrame(leaderboard_data)
        
        # Sort by composite score
        if "composite_score" in leaderboard_df.columns:
            leaderboard_df = leaderboard_df.sort_values("composite_score", ascending=False)
        
        return leaderboard_df
    
    def save_benchmark_results(self, filepath: str) -> None:
        """
        Save benchmark results to file.
        
        Args:
            filepath: Path to save results
        """
        import json
        
        # Convert numpy types to Python types for JSON serialization
        serializable_results = {}
        for model_name, results in self.benchmark_results.items():
            serializable_results[model_name] = self._make_serializable(results)
        
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Benchmark results saved to {filepath}")
    
    def _make_serializable(self, obj):
        """Convert numpy types to Python types for JSON serialization."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
