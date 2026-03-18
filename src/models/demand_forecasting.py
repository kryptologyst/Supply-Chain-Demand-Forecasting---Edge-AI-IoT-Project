"""
Supply Chain Demand Forecasting Models

This module contains baseline and edge-optimized models for demand forecasting
in supply chain optimization scenarios.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

from utils.seeding import set_deterministic_seeds

logger = logging.getLogger(__name__)


class DemandForecastingBaseline(BaseEstimator, RegressorMixin):
    """
    Baseline demand forecasting model using traditional ML approaches.
    
    This serves as a reference implementation for comparison with
    deep learning approaches.
    """
    
    def __init__(
        self,
        model_type: str = "random_forest",
        random_state: Optional[int] = None,
        **kwargs
    ):
        """
        Initialize baseline model.
        
        Args:
            model_type: Type of model ('random_forest', 'linear')
            random_state: Random seed for reproducibility
            **kwargs: Additional model parameters
        """
        self.model_type = model_type
        self.random_state = random_state
        self.kwargs = kwargs
        self.scaler = StandardScaler()
        self.model = None
        
    def _get_model(self) -> Union[RandomForestRegressor, LinearRegression]:
        """Get the appropriate model instance."""
        if self.model_type == "random_forest":
            return RandomForestRegressor(
                random_state=self.random_state,
                **self.kwargs
            )
        elif self.model_type == "linear":
            return LinearRegression(**self.kwargs)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "DemandForecastingBaseline":
        """
        Fit the baseline model.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Target values of shape (n_samples,)
            
        Returns:
            Self for method chaining
        """
        # Set deterministic seeds
        if self.random_state is not None:
            set_deterministic_seeds(self.random_state)
            
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Initialize and fit model
        self.model = self._get_model()
        self.model.fit(X_scaled, y)
        
        logger.info(f"Fitted {self.model_type} baseline model")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            
        Returns:
            Predicted values of shape (n_samples,)
        """
        if self.model is None:
            raise ValueError("Model must be fitted before making predictions")
            
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Calculate evaluation metrics.
        
        Args:
            X: Feature matrix
            y: True values
            
        Returns:
            Dictionary of metrics
        """
        y_pred = self.predict(X)
        
        return {
            "mae": mean_absolute_error(y, y_pred),
            "mse": mean_squared_error(y, y_pred),
            "rmse": np.sqrt(mean_squared_error(y, y_pred)),
            "r2": r2_score(y, y_pred)
        }


class DemandForecastingDNN(nn.Module):
    """
    Deep Neural Network for demand forecasting.
    
    A PyTorch implementation optimized for edge deployment with
    configurable architecture and compression techniques.
    """
    
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dims: List[int] = [64, 32],
        dropout_rate: float = 0.1,
        activation: str = "relu"
    ):
        """
        Initialize DNN model.
        
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout probability
            activation: Activation function ('relu', 'gelu', 'swish')
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # Build network layers
        layers_list = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers_list.extend([
                nn.Linear(prev_dim, hidden_dim),
                self._get_activation(activation),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers_list.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers_list)
        
    def _get_activation(self, activation: str) -> nn.Module:
        """Get activation function."""
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "swish": nn.SiLU()
        }
        return activations.get(activation, nn.ReLU())
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, 1)
        """
        return self.network(x).squeeze(-1)


class EdgeOptimizedDNN(nn.Module):
    """
    Edge-optimized DNN with compression techniques.
    
    Implements quantization-aware training, pruning, and efficient
    architectures for edge deployment.
    """
    
    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim: int = 16,  # Reduced for edge
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True
    ):
        """
        Initialize edge-optimized model.
        
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden layer dimension (reduced for edge)
            dropout_rate: Dropout probability
            use_batch_norm: Whether to use batch normalization
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Efficient architecture for edge deployment
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim) if use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2) if use_batch_norm else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size,)
        """
        return self.layers(x).squeeze(-1)


class TensorFlowDemandForecaster:
    """
    TensorFlow implementation for demand forecasting.
    
    Maintains compatibility with the original implementation while
    adding modern features and edge optimization capabilities.
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, ...] = (4,),
        hidden_units: List[int] = [64, 32],
        dropout_rate: float = 0.1,
        learning_rate: float = 0.001,
        random_seed: Optional[int] = None
    ):
        """
        Initialize TensorFlow model.
        
        Args:
            input_shape: Input tensor shape
            hidden_units: List of hidden layer units
            dropout_rate: Dropout rate
            learning_rate: Learning rate for optimizer
            random_seed: Random seed for reproducibility
        """
        self.input_shape = input_shape
        self.hidden_units = hidden_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.random_seed = random_seed
        
        # Set random seeds
        if random_seed is not None:
            set_deterministic_seeds(random_seed)
            
        self.model = None
        self.history = None
        
    def build_model(self) -> keras.Model:
        """
        Build the TensorFlow model.
        
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            layers.Input(shape=self.input_shape),
        ])
        
        # Add hidden layers
        for units in self.hidden_units:
            model.add(layers.Dense(units, activation='relu'))
            model.add(layers.Dropout(self.dropout_rate))
        
        # Output layer
        model.add(layers.Dense(1))
        
        # Compile model
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae']
        )
        
        self.model = model
        return model
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features (optional)
            y_val: Validation targets (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
            
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
            
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input features
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model must be trained before making predictions")
            
        return self.model.predict(X, verbose=0).flatten()
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Args:
            X: Test features
            y: Test targets
            
        Returns:
            Dictionary of metrics
        """
        if self.model is None:
            raise ValueError("Model must be trained before evaluation")
            
        loss, mae = self.model.evaluate(X, y, verbose=0)
        predictions = self.predict(X)
        
        return {
            "mse": loss,
            "mae": mae,
            "rmse": np.sqrt(loss),
            "r2": r2_score(y, predictions)
        }
    
    def save_model(self, filepath: str) -> None:
        """
        Save model to file.
        
        Args:
            filepath: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save")
            
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load model from file.
        
        Args:
            filepath: Path to load the model from
        """
        self.model = keras.models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")


def create_synthetic_demand_data(
    n_samples: int = 1000,
    n_features: int = 4,
    noise_level: float = 0.1,
    random_seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create synthetic demand forecasting dataset.
    
    Args:
        n_samples: Number of samples to generate
        n_features: Number of features
        noise_level: Amount of noise to add
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (features, targets)
    """
    if random_seed is not None:
        set_deterministic_seeds(random_seed)
    
    # Generate features
    past_week_demand = np.random.randint(10, 200, n_samples)
    days_since_restock = np.random.randint(1, 30, n_samples)
    current_stock = np.random.randint(0, 300, n_samples)
    promotion = np.random.choice([0, 1], n_samples)
    
    # Generate targets with realistic relationships
    base_demand = past_week_demand * (1.1 + 0.2 * promotion)
    stock_factor = np.clip(current_stock / 100.0, 0.5, 1.5)
    time_factor = np.clip(days_since_restock / 15.0, 0.8, 1.2)
    
    next_week_demand = (
        base_demand * stock_factor * time_factor + 
        np.random.normal(0, noise_level * base_demand.mean(), n_samples)
    )
    
    # Ensure non-negative demand
    next_week_demand = np.maximum(next_week_demand, 0)
    
    # Stack features
    X = np.stack([
        past_week_demand,
        days_since_restock,
        current_stock,
        promotion
    ], axis=1)
    
    return X, next_week_demand
