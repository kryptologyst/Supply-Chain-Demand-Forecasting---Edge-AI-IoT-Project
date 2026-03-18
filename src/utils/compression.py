"""
Model compression and optimization utilities.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.quantization import quantize_dynamic, quantize_static
import tensorflow as tf
from tensorflow import keras
import tensorflow_model_optimization as tfmot

logger = logging.getLogger(__name__)


class ModelCompressor:
    """
    Model compression utilities for edge deployment.
    """
    
    def __init__(self, model: nn.Module):
        """
        Initialize compressor.
        
        Args:
            model: PyTorch model to compress
        """
        self.model = model
        self.original_state = None
        
    def prune_model(
        self,
        pruning_ratio: float = 0.2,
        pruning_type: str = "magnitude"
    ) -> nn.Module:
        """
        Apply pruning to the model.
        
        Args:
            pruning_ratio: Fraction of parameters to prune
            pruning_type: Type of pruning ('magnitude', 'structured')
            
        Returns:
            Pruned model
        """
        if pruning_type == "magnitude":
            return self._magnitude_pruning(pruning_ratio)
        elif pruning_type == "structured":
            return self._structured_pruning(pruning_ratio)
        else:
            raise ValueError(f"Unknown pruning type: {pruning_type}")
    
    def _magnitude_pruning(self, pruning_ratio: float) -> nn.Module:
        """Apply magnitude-based pruning."""
        # Save original state
        self.original_state = self.model.state_dict().copy()
        
        # Apply pruning to all linear layers
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                prune.l1_unstructured(module, name='weight', amount=pruning_ratio)
                prune.remove(module, 'weight')
        
        logger.info(f"Applied magnitude pruning with ratio {pruning_ratio}")
        return self.model
    
    def _structured_pruning(self, pruning_ratio: float) -> nn.Module:
        """Apply structured pruning."""
        # Save original state
        self.original_state = self.model.state_dict().copy()
        
        # Apply structured pruning
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                prune.ln_structured(
                    module, name='weight', amount=pruning_ratio, n=2, dim=0
                )
                prune.remove(module, 'weight')
        
        logger.info(f"Applied structured pruning with ratio {pruning_ratio}")
        return self.model
    
    def quantize_model(
        self,
        quantization_type: str = "dynamic",
        calibration_data: Optional[torch.Tensor] = None
    ) -> nn.Module:
        """
        Apply quantization to the model.
        
        Args:
            quantization_type: Type of quantization ('dynamic', 'static')
            calibration_data: Data for static quantization calibration
            
        Returns:
            Quantized model
        """
        if quantization_type == "dynamic":
            return self._dynamic_quantization()
        elif quantization_type == "static":
            return self._static_quantization(calibration_data)
        else:
            raise ValueError(f"Unknown quantization type: {quantization_type}")
    
    def _dynamic_quantization(self) -> nn.Module:
        """Apply dynamic quantization."""
        quantized_model = quantize_dynamic(
            self.model, {nn.Linear}, dtype=torch.qint8
        )
        logger.info("Applied dynamic quantization")
        return quantized_model
    
    def _static_quantization(self, calibration_data: torch.Tensor) -> nn.Module:
        """Apply static quantization."""
        if calibration_data is None:
            raise ValueError("Calibration data required for static quantization")
            
        # Set model to evaluation mode
        self.model.eval()
        
        # Prepare quantization
        self.model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        torch.quantization.prepare(self.model, inplace=True)
        
        # Calibrate with sample data
        with torch.no_grad():
            for batch in calibration_data:
                self.model(batch)
        
        # Convert to quantized model
        quantized_model = torch.quantization.convert(self.model, inplace=False)
        logger.info("Applied static quantization")
        return quantized_model
    
    def restore_original(self) -> nn.Module:
        """
        Restore original model state.
        
        Returns:
            Original model
        """
        if self.original_state is None:
            raise ValueError("No original state saved")
            
        self.model.load_state_dict(self.original_state)
        logger.info("Restored original model state")
        return self.model


class TensorFlowCompressor:
    """
    TensorFlow model compression utilities.
    """
    
    def __init__(self, model: keras.Model):
        """
        Initialize TensorFlow compressor.
        
        Args:
            model: TensorFlow model to compress
        """
        self.model = model
        
    def prune_model(self, pruning_ratio: float = 0.2) -> keras.Model:
        """
        Apply pruning to TensorFlow model.
        
        Args:
            pruning_ratio: Fraction of parameters to prune
            
        Returns:
            Pruned model
        """
        pruning_params = {
            'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
                initial_sparsity=0.0,
                final_sparsity=pruning_ratio,
                begin_step=0,
                end_step=1000
            )
        }
        
        pruned_model = tfmot.sparsity.keras.prune_low_magnitude(
            self.model, **pruning_params
        )
        
        logger.info(f"Applied TensorFlow pruning with ratio {pruning_ratio}")
        return pruned_model
    
    def quantize_model(self, quantization_type: str = "dynamic") -> keras.Model:
        """
        Apply quantization to TensorFlow model.
        
        Args:
            quantization_type: Type of quantization ('dynamic', 'int8')
            
        Returns:
            Quantized model
        """
        if quantization_type == "dynamic":
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            tflite_model = converter.convert()
            
            # Load back as TFLite model
            interpreter = tf.lite.Interpreter(model_content=tflite_model)
            interpreter.allocate_tensors()
            
            logger.info("Applied TensorFlow dynamic quantization")
            return interpreter
            
        elif quantization_type == "int8":
            converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.int8]
            tflite_model = converter.convert()
            
            interpreter = tf.lite.Interpreter(model_content=tflite_model)
            interpreter.allocate_tensors()
            
            logger.info("Applied TensorFlow INT8 quantization")
            return interpreter
        
        else:
            raise ValueError(f"Unknown quantization type: {quantization_type}")


def calculate_model_size(model: Union[nn.Module, keras.Model]) -> Dict[str, float]:
    """
    Calculate model size metrics.
    
    Args:
        model: Model to analyze
        
    Returns:
        Dictionary with size metrics
    """
    if isinstance(model, nn.Module):
        return _calculate_pytorch_model_size(model)
    elif isinstance(model, keras.Model):
        return _calculate_tensorflow_model_size(model)
    else:
        raise ValueError("Unsupported model type")


def _calculate_pytorch_model_size(model: nn.Module) -> Dict[str, float]:
    """Calculate PyTorch model size."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Estimate model size in MB (assuming float32)
    model_size_mb = total_params * 4 / (1024 * 1024)
    
    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "model_size_mb": model_size_mb
    }


def _calculate_tensorflow_model_size(model: keras.Model) -> Dict[str, float]:
    """Calculate TensorFlow model size."""
    total_params = model.count_params()
    
    # Estimate model size in MB (assuming float32)
    model_size_mb = total_params * 4 / (1024 * 1024)
    
    return {
        "total_parameters": total_params,
        "trainable_parameters": total_params,  # Simplified for TF
        "model_size_mb": model_size_mb
    }


def benchmark_inference_speed(
    model: Union[nn.Module, keras.Model],
    input_shape: Tuple[int, ...],
    num_runs: int = 100,
    warmup_runs: int = 10
) -> Dict[str, float]:
    """
    Benchmark model inference speed.
    
    Args:
        model: Model to benchmark
        input_shape: Input tensor shape
        num_runs: Number of benchmark runs
        warmup_runs: Number of warmup runs
        
    Returns:
        Dictionary with timing metrics
    """
    if isinstance(model, nn.Module):
        return _benchmark_pytorch_inference(model, input_shape, num_runs, warmup_runs)
    elif isinstance(model, keras.Model):
        return _benchmark_tensorflow_inference(model, input_shape, num_runs, warmup_runs)
    else:
        raise ValueError("Unsupported model type")


def _benchmark_pytorch_inference(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    num_runs: int,
    warmup_runs: int
) -> Dict[str, float]:
    """Benchmark PyTorch model inference."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, *input_shape).to(device)
    
    # Warmup runs
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_input)
    
    # Benchmark runs
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            end_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            
            if torch.cuda.is_available():
                start_time.record()
                _ = model(dummy_input)
                end_time.record()
                torch.cuda.synchronize()
                times.append(start_time.elapsed_time(end_time) / 1000.0)  # Convert to seconds
            else:
                import time
                start = time.time()
                _ = model(dummy_input)
                end = time.time()
                times.append(end - start)
    
    return {
        "mean_inference_time_ms": np.mean(times) * 1000,
        "std_inference_time_ms": np.std(times) * 1000,
        "min_inference_time_ms": np.min(times) * 1000,
        "max_inference_time_ms": np.max(times) * 1000,
        "fps": 1.0 / np.mean(times)
    }


def _benchmark_tensorflow_inference(
    model: keras.Model,
    input_shape: Tuple[int, ...],
    num_runs: int,
    warmup_runs: int
) -> Dict[str, float]:
    """Benchmark TensorFlow model inference."""
    # Create dummy input
    dummy_input = np.random.randn(1, *input_shape).astype(np.float32)
    
    # Warmup runs
    for _ in range(warmup_runs):
        _ = model.predict(dummy_input, verbose=0)
    
    # Benchmark runs
    times = []
    for _ in range(num_runs):
        import time
        start = time.time()
        _ = model.predict(dummy_input, verbose=0)
        end = time.time()
        times.append(end - start)
    
    return {
        "mean_inference_time_ms": np.mean(times) * 1000,
        "std_inference_time_ms": np.std(times) * 1000,
        "min_inference_time_ms": np.min(times) * 1000,
        "max_inference_time_ms": np.max(times) * 1000,
        "fps": 1.0 / np.mean(times)
    }
