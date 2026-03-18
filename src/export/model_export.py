"""
Model export and deployment utilities for edge devices.

Supports export to various edge runtime formats including TFLite,
ONNX, OpenVINO, and CoreML.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.onnx
import tensorflow as tf
from tensorflow import keras
import onnx
import onnxruntime as ort
import openvino as ov
import coremltools as ct

logger = logging.getLogger(__name__)


class ModelExporter:
    """
    Export models to various edge runtime formats.
    """
    
    def __init__(self, output_dir: str = "exported_models"):
        """
        Initialize exporter.
        
        Args:
            output_dir: Directory to save exported models
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def export_pytorch_to_onnx(
        self,
        model: torch.nn.Module,
        input_shape: Tuple[int, ...],
        model_name: str = "model",
        opset_version: int = 11
    ) -> str:
        """
        Export PyTorch model to ONNX format.
        
        Args:
            model: PyTorch model to export
            input_shape: Input tensor shape
            model_name: Name for the exported model
            opset_version: ONNX opset version
            
        Returns:
            Path to exported ONNX model
        """
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(1, *input_shape)
        
        # Export to ONNX
        onnx_path = self.output_dir / f"{model_name}.onnx"
        
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        logger.info(f"Exported PyTorch model to ONNX: {onnx_path}")
        return str(onnx_path)
    
    def export_tensorflow_to_tflite(
        self,
        model: keras.Model,
        model_name: str = "model",
        quantization: str = "dynamic"
    ) -> str:
        """
        Export TensorFlow model to TFLite format.
        
        Args:
            model: TensorFlow model to export
            model_name: Name for the exported model
            quantization: Quantization type ('none', 'dynamic', 'int8')
            
        Returns:
            Path to exported TFLite model
        """
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        
        if quantization == "dynamic":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        elif quantization == "int8":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.int8]
        
        tflite_model = converter.convert()
        
        tflite_path = self.output_dir / f"{model_name}.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        logger.info(f"Exported TensorFlow model to TFLite: {tflite_path}")
        return str(tflite_path)
    
    def export_onnx_to_openvino(
        self,
        onnx_path: str,
        model_name: str = "model"
    ) -> str:
        """
        Export ONNX model to OpenVINO format.
        
        Args:
            onnx_path: Path to ONNX model
            model_name: Name for the exported model
            
        Returns:
            Path to exported OpenVINO model directory
        """
        # Load ONNX model
        onnx_model = onnx.load(onnx_path)
        
        # Convert to OpenVINO
        ov_model = ov.convert_model(onnx_model)
        
        # Save OpenVINO model
        ov_path = self.output_dir / f"{model_name}_openvino"
        ov.save_model(ov_model, str(ov_path))
        
        logger.info(f"Exported ONNX model to OpenVINO: {ov_path}")
        return str(ov_path)
    
    def export_tensorflow_to_coreml(
        self,
        model: keras.Model,
        model_name: str = "model",
        input_names: List[str] = None
    ) -> str:
        """
        Export TensorFlow model to CoreML format.
        
        Args:
            model: TensorFlow model to export
            model_name: Name for the exported model
            input_names: List of input names
            
        Returns:
            Path to exported CoreML model
        """
        if input_names is None:
            input_names = ["input"]
        
        # Convert to CoreML
        coreml_model = ct.convert(
            model,
            inputs=[ct.TensorType(shape=(1, 4), name=name) for name in input_names]
        )
        
        # Save CoreML model
        coreml_path = self.output_dir / f"{model_name}.mlmodel"
        coreml_model.save(str(coreml_path))
        
        logger.info(f"Exported TensorFlow model to CoreML: {coreml_path}")
        return str(coreml_path)


class EdgeRuntime:
    """
    Base class for edge runtime inference.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize edge runtime.
        
        Args:
            model_path: Path to the model file
        """
        self.model_path = model_path
        self.model = None
        
    def load_model(self) -> None:
        """Load the model for inference."""
        raise NotImplementedError
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """
        Run inference on input data.
        
        Args:
            input_data: Input data array
            
        Returns:
            Prediction results
        """
        raise NotImplementedError
    
    def benchmark_inference(
        self,
        input_shape: Tuple[int, ...],
        num_runs: int = 100,
        warmup_runs: int = 10
    ) -> Dict[str, float]:
        """
        Benchmark inference performance.
        
        Args:
            input_shape: Input tensor shape
            num_runs: Number of benchmark runs
            warmup_runs: Number of warmup runs
            
        Returns:
            Dictionary with timing metrics
        """
        if self.model is None:
            self.load_model()
        
        # Create dummy input
        dummy_input = np.random.randn(1, *input_shape).astype(np.float32)
        
        # Warmup runs
        for _ in range(warmup_runs):
            _ = self.predict(dummy_input)
        
        # Benchmark runs
        import time
        times = []
        for _ in range(num_runs):
            start = time.time()
            _ = self.predict(dummy_input)
            end = time.time()
            times.append(end - start)
        
        return {
            "mean_inference_time_ms": np.mean(times) * 1000,
            "std_inference_time_ms": np.std(times) * 1000,
            "min_inference_time_ms": np.min(times) * 1000,
            "max_inference_time_ms": np.max(times) * 1000,
            "fps": 1.0 / np.mean(times)
        }


class TFLiteRuntime(EdgeRuntime):
    """
    TensorFlow Lite runtime for edge inference.
    """
    
    def load_model(self) -> None:
        """Load TFLite model."""
        self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
        self.interpreter.allocate_tensors()
        
        # Get input and output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        logger.info("Loaded TFLite model")
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """
        Run TFLite inference.
        
        Args:
            input_data: Input data array
            
        Returns:
            Prediction results
        """
        if self.model is None:
            self.load_model()
        
        # Set input tensor
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        
        # Run inference
        self.interpreter.invoke()
        
        # Get output
        output = self.interpreter.get_tensor(self.output_details[0]['index'])
        return output


class ONNXRuntime(EdgeRuntime):
    """
    ONNX Runtime for edge inference.
    """
    
    def load_model(self) -> None:
        """Load ONNX model."""
        self.session = ort.InferenceSession(self.model_path)
        
        # Get input and output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        logger.info("Loaded ONNX model")
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """
        Run ONNX inference.
        
        Args:
            input_data: Input data array
            
        Returns:
            Prediction results
        """
        if self.model is None:
            self.load_model()
        
        # Run inference
        output = self.session.run(
            [self.output_name],
            {self.input_name: input_data}
        )
        
        return output[0]


class OpenVINORuntime(EdgeRuntime):
    """
    OpenVINO runtime for edge inference.
    """
    
    def load_model(self) -> None:
        """Load OpenVINO model."""
        # Initialize OpenVINO core
        core = ov.Core()
        
        # Load model
        self.model = core.read_model(self.model_path)
        self.compiled_model = core.compile_model(self.model, "CPU")
        
        # Get input and output
        self.input_layer = self.compiled_model.input(0)
        self.output_layer = self.compiled_model.output(0)
        
        logger.info("Loaded OpenVINO model")
    
    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """
        Run OpenVINO inference.
        
        Args:
            input_data: Input data array
            
        Returns:
            Prediction results
        """
        if self.model is None:
            self.load_model()
        
        # Run inference
        result = self.compiled_model([input_data])[self.output_layer]
        return result


class ModelDeploymentManager:
    """
    Manages model deployment across different edge platforms.
    """
    
    def __init__(self, export_dir: str = "exported_models"):
        """
        Initialize deployment manager.
        
        Args:
            export_dir: Directory containing exported models
        """
        self.export_dir = Path(export_dir)
        self.exporter = ModelExporter(export_dir)
        self.runtimes = {}
        
    def deploy_model(
        self,
        model: Union[torch.nn.Module, keras.Model],
        model_name: str,
        input_shape: Tuple[int, ...],
        target_platforms: List[str] = None
    ) -> Dict[str, str]:
        """
        Deploy model to multiple edge platforms.
        
        Args:
            model: Model to deploy
            model_name: Name for the model
            input_shape: Input tensor shape
            target_platforms: List of target platforms
            
        Returns:
            Dictionary mapping platforms to model paths
        """
        if target_platforms is None:
            target_platforms = ["tflite", "onnx", "openvino"]
        
        deployed_models = {}
        
        if isinstance(model, keras.Model):
            # TensorFlow model
            if "tflite" in target_platforms:
                tflite_path = self.exporter.export_tensorflow_to_tflite(
                    model, model_name
                )
                deployed_models["tflite"] = tflite_path
            
            if "coreml" in target_platforms:
                coreml_path = self.exporter.export_tensorflow_to_coreml(
                    model, model_name
                )
                deployed_models["coreml"] = coreml_path
        
        if isinstance(model, torch.nn.Module):
            # PyTorch model
            if "onnx" in target_platforms:
                onnx_path = self.exporter.export_pytorch_to_onnx(
                    model, input_shape, model_name
                )
                deployed_models["onnx"] = onnx_path
                
                if "openvino" in target_platforms:
                    ov_path = self.exporter.export_onnx_to_openvino(
                        onnx_path, model_name
                    )
                    deployed_models["openvino"] = ov_path
        
        logger.info(f"Deployed model {model_name} to platforms: {list(deployed_models.keys())}")
        return deployed_models
    
    def benchmark_deployed_models(
        self,
        model_paths: Dict[str, str],
        input_shape: Tuple[int, ...]
    ) -> Dict[str, Dict[str, float]]:
        """
        Benchmark all deployed models.
        
        Args:
            model_paths: Dictionary mapping platforms to model paths
            input_shape: Input tensor shape
            
        Returns:
            Dictionary with benchmark results for each platform
        """
        results = {}
        
        for platform, model_path in model_paths.items():
            try:
                if platform == "tflite":
                    runtime = TFLiteRuntime(model_path)
                elif platform == "onnx":
                    runtime = ONNXRuntime(model_path)
                elif platform == "openvino":
                    runtime = OpenVINORuntime(model_path)
                else:
                    logger.warning(f"Unknown platform: {platform}")
                    continue
                
                benchmark_results = runtime.benchmark_inference(input_shape)
                results[platform] = benchmark_results
                
                logger.info(f"Benchmarked {platform}: {benchmark_results['mean_inference_time_ms']:.2f}ms")
                
            except Exception as e:
                logger.error(f"Failed to benchmark {platform}: {e}")
                results[platform] = {"error": str(e)}
        
        return results
