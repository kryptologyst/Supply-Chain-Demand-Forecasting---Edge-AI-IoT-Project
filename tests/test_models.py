"""
Unit tests for Supply Chain Demand Forecasting models.
"""

import pytest
import numpy as np
import torch
from sklearn.model_selection import train_test_split

# Add src to path for imports
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.demand_forecasting import (
    DemandForecastingBaseline,
    DemandForecastingDNN,
    EdgeOptimizedDNN,
    TensorFlowDemandForecaster,
    create_synthetic_demand_data
)
from utils.seeding import set_deterministic_seeds
from utils.compression import ModelCompressor, calculate_model_size
from utils.evaluation import ModelEvaluator


class TestDemandForecasting:
    """Test cases for demand forecasting models."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        set_deterministic_seeds(42)
        X, y = create_synthetic_demand_data(n_samples=100, random_seed=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test
    
    def test_synthetic_data_generation(self):
        """Test synthetic data generation."""
        X, y = create_synthetic_demand_data(n_samples=50, random_seed=42)
        
        assert X.shape == (50, 4), "Feature matrix should have correct shape"
        assert y.shape == (50,), "Target vector should have correct shape"
        assert np.all(y >= 0), "Demand should be non-negative"
        assert np.all(X >= 0), "Features should be non-negative"
    
    def test_baseline_random_forest(self, sample_data):
        """Test Random Forest baseline model."""
        X_train, X_test, y_train, y_test = sample_data
        
        model = DemandForecastingBaseline(
            model_type="random_forest",
            random_state=42,
            n_estimators=10  # Small for testing
        )
        
        # Test fit
        model.fit(X_train, y_train)
        assert model.model is not None, "Model should be fitted"
        
        # Test predict
        predictions = model.predict(X_test)
        assert len(predictions) == len(y_test), "Predictions should match test size"
        
        # Test score
        metrics = model.score(X_test, y_test)
        assert "mae" in metrics, "Should include MAE metric"
        assert "r2" in metrics, "Should include R² metric"
        assert metrics["mae"] >= 0, "MAE should be non-negative"
    
    def test_baseline_linear_regression(self, sample_data):
        """Test Linear Regression baseline model."""
        X_train, X_test, y_train, y_test = sample_data
        
        model = DemandForecastingBaseline(
            model_type="linear",
            random_state=42
        )
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        
        assert len(predictions) == len(y_test), "Predictions should match test size"
        assert not np.any(np.isnan(predictions)), "Predictions should not contain NaN"
    
    def test_pytorch_dnn(self, sample_data):
        """Test PyTorch DNN model."""
        X_train, X_test, y_train, y_test = sample_data
        
        model = DemandForecastingDNN(
            input_dim=X_train.shape[1],
            hidden_dims=[32, 16],
            dropout_rate=0.1
        )
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train)
        X_test_tensor = torch.FloatTensor(X_test)
        
        # Test forward pass
        model.eval()
        with torch.no_grad():
            predictions = model(X_test_tensor)
            assert predictions.shape == (len(y_test),), "Output shape should be correct"
            assert not torch.any(torch.isnan(predictions)), "Predictions should not contain NaN"
    
    def test_edge_optimized_dnn(self, sample_data):
        """Test Edge-optimized DNN model."""
        X_train, X_test, y_train, y_test = sample_data
        
        model = EdgeOptimizedDNN(
            input_dim=X_train.shape[1],
            hidden_dim=8,
            dropout_rate=0.1
        )
        
        # Test forward pass
        X_test_tensor = torch.FloatTensor(X_test)
        model.eval()
        with torch.no_grad():
            predictions = model(X_test_tensor)
            assert predictions.shape == (len(y_test),), "Output shape should be correct"
    
    def test_tensorflow_forecaster(self, sample_data):
        """Test TensorFlow demand forecaster."""
        X_train, X_test, y_train, y_test = sample_data
        
        model = TensorFlowDemandForecaster(
            input_shape=(X_train.shape[1],),
            hidden_units=[32, 16],
            dropout_rate=0.1,
            random_seed=42
        )
        
        # Test model building
        tf_model = model.build_model()
        assert tf_model is not None, "TensorFlow model should be built"
        
        # Test training
        history = model.fit(X_train, y_train, epochs=5, verbose=0)
        assert history is not None, "Training history should be available"
        
        # Test prediction
        predictions = model.predict(X_test)
        assert len(predictions) == len(y_test), "Predictions should match test size"
        
        # Test evaluation
        metrics = model.evaluate(X_test, y_test)
        assert "mae" in metrics, "Should include MAE metric"
        assert "r2" in metrics, "Should include R² metric"


class TestModelCompression:
    """Test cases for model compression utilities."""
    
    def test_model_size_calculation(self):
        """Test model size calculation."""
        model = DemandForecastingDNN(input_dim=4, hidden_dims=[32, 16])
        
        size_metrics = calculate_model_size(model)
        
        assert "total_parameters" in size_metrics, "Should include total parameters"
        assert "model_size_mb" in size_metrics, "Should include model size in MB"
        assert size_metrics["total_parameters"] > 0, "Should have positive parameter count"
        assert size_metrics["model_size_mb"] > 0, "Should have positive model size"
    
    def test_model_compressor(self):
        """Test model compression."""
        model = DemandForecastingDNN(input_dim=4, hidden_dims=[32, 16])
        compressor = ModelCompressor(model)
        
        # Test pruning
        pruned_model = compressor.prune_model(pruning_ratio=0.1)
        assert pruned_model is not None, "Pruned model should be returned"
        
        # Test quantization
        quantized_model = compressor.quantize_model(quantization_type="dynamic")
        assert quantized_model is not None, "Quantized model should be returned"


class TestEvaluation:
    """Test cases for evaluation utilities."""
    
    def test_model_evaluator(self):
        """Test model evaluator."""
        evaluator = ModelEvaluator()
        
        # Create dummy data
        y_true = np.array([10, 20, 30, 40, 50])
        y_pred = np.array([12, 18, 32, 38, 52])
        
        metrics = evaluator.evaluate_accuracy(y_true, y_pred, "test_model")
        
        assert "mae" in metrics, "Should include MAE"
        assert "rmse" in metrics, "Should include RMSE"
        assert "r2" in metrics, "Should include R²"
        assert metrics["mae"] >= 0, "MAE should be non-negative"
        assert metrics["rmse"] >= 0, "RMSE should be non-negative"


class TestSeeding:
    """Test cases for seeding utilities."""
    
    def test_deterministic_seeds(self):
        """Test deterministic seeding."""
        # Generate data with same seed
        set_deterministic_seeds(42)
        X1, y1 = create_synthetic_demand_data(n_samples=10, random_seed=42)
        
        set_deterministic_seeds(42)
        X2, y2 = create_synthetic_demand_data(n_samples=10, random_seed=42)
        
        # Should be identical
        np.testing.assert_array_equal(X1, X2, "Data should be identical with same seed")
        np.testing.assert_array_equal(y1, y2, "Targets should be identical with same seed")


if __name__ == "__main__":
    pytest.main([__file__])
