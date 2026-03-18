#!/usr/bin/env python3
"""
Simple test script to verify the basic functionality of the Supply Chain
Demand Forecasting system.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

import numpy as np
from models.demand_forecasting import (
    create_synthetic_demand_data,
    TensorFlowDemandForecaster,
    DemandForecastingBaseline
)
from utils.seeding import set_deterministic_seeds
from utils.evaluation import ModelEvaluator

def main():
    """Run basic functionality test."""
    print("🚀 Testing Supply Chain Demand Forecasting System")
    print("=" * 60)
    
    # Set random seeds for reproducibility
    set_deterministic_seeds(42)
    print("✅ Set deterministic seeds")
    
    # Generate synthetic data
    print("📊 Generating synthetic demand data...")
    X, y = create_synthetic_demand_data(n_samples=500, random_seed=42)
    print(f"   Generated {X.shape[0]} samples with {X.shape[1]} features")
    print(f"   Target range: {y.min():.1f} - {y.max():.1f}")
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"   Train set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    
    # Test baseline models
    print("\n🔧 Testing baseline models...")
    
    # Random Forest
    rf_model = DemandForecastingBaseline(
        model_type="random_forest",
        random_state=42,
        n_estimators=50
    )
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    rf_metrics = rf_model.score(X_test, y_test)
    print(f"   Random Forest - MAE: {rf_metrics['mae']:.2f}, R²: {rf_metrics['r2']:.3f}")
    
    # Linear Regression
    lr_model = DemandForecastingBaseline(
        model_type="linear",
        random_state=42
    )
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_metrics = lr_model.score(X_test, y_test)
    print(f"   Linear Regression - MAE: {lr_metrics['mae']:.2f}, R²: {lr_metrics['r2']:.3f}")
    
    # Test TensorFlow model
    print("\n🧠 Testing TensorFlow model...")
    tf_model = TensorFlowDemandForecaster(
        input_shape=(X_train.shape[1],),
        hidden_units=[32, 16],
        dropout_rate=0.1,
        random_seed=42
    )
    
    tf_model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)
    tf_pred = tf_model.predict(X_test)
    tf_metrics = tf_model.evaluate(X_test, y_test)
    print(f"   TensorFlow DNN - MAE: {tf_metrics['mae']:.2f}, R²: {tf_metrics['r2']:.3f}")
    
    # Test evaluation
    print("\n📈 Testing evaluation metrics...")
    evaluator = ModelEvaluator()
    
    # Evaluate Random Forest
    rf_eval = evaluator.evaluate_accuracy(y_test, rf_pred, "Random Forest")
    print(f"   Random Forest evaluation - MAE: {rf_eval['mae']:.2f}")
    
    # Evaluate TensorFlow model
    tf_eval = evaluator.evaluate_accuracy(y_test, tf_pred, "TensorFlow")
    print(f"   TensorFlow evaluation - MAE: {tf_eval['mae']:.2f}")
    
    # Model comparison
    print("\n🏆 Model Performance Summary:")
    print("   " + "-" * 50)
    print(f"   {'Model':<20} {'MAE':<10} {'R²':<10}")
    print("   " + "-" * 50)
    print(f"   {'Random Forest':<20} {rf_metrics['mae']:<10.2f} {rf_metrics['r2']:<10.3f}")
    print(f"   {'Linear Regression':<20} {lr_metrics['mae']:<10.2f} {lr_metrics['r2']:<10.3f}")
    print(f"   {'TensorFlow DNN':<20} {tf_metrics['mae']:<10.2f} {tf_metrics['r2']:<10.3f}")
    
    # Edge simulation
    print("\n⚡ Simulating edge constraints...")
    
    # Calculate model sizes (simplified)
    rf_size = 0.1  # MB (estimated)
    lr_size = 0.001  # MB (estimated)
    tf_size = 0.5  # MB (estimated)
    
    print(f"   Random Forest model size: ~{rf_size} MB")
    print(f"   Linear Regression model size: ~{lr_size} MB")
    print(f"   TensorFlow DNN model size: ~{tf_size} MB")
    
    # Simulate inference times
    import time
    
    # Random Forest inference
    start = time.time()
    _ = rf_model.predict(X_test[:10])
    rf_time = (time.time() - start) * 1000 / 10  # ms per sample
    
    # Linear Regression inference
    start = time.time()
    _ = lr_model.predict(X_test[:10])
    lr_time = (time.time() - start) * 1000 / 10  # ms per sample
    
    # TensorFlow inference
    start = time.time()
    _ = tf_model.predict(X_test[:10])
    tf_time = (time.time() - start) * 1000 / 10  # ms per sample
    
    print(f"\n⏱️  Inference Performance:")
    print(f"   Random Forest: {rf_time:.1f} ms/sample")
    print(f"   Linear Regression: {lr_time:.1f} ms/sample")
    print(f"   TensorFlow DNN: {tf_time:.1f} ms/sample")
    
    # Edge suitability
    print(f"\n📱 Edge Device Suitability:")
    edge_threshold_ms = 100  # ms
    edge_threshold_mb = 50   # MB
    
    models_info = [
        ("Random Forest", rf_metrics['mae'], rf_size, rf_time),
        ("Linear Regression", lr_metrics['mae'], lr_size, lr_time),
        ("TensorFlow DNN", tf_metrics['mae'], tf_size, tf_time)
    ]
    
    for name, mae, size, time_ms in models_info:
        suitable = size <= edge_threshold_mb and time_ms <= edge_threshold_ms
        status = "✅ Suitable" if suitable else "⚠️  May need optimization"
        print(f"   {name}: {status} (MAE: {mae:.2f}, Size: {size:.1f}MB, Time: {time_ms:.1f}ms)")
    
    print("\n" + "=" * 60)
    print("✅ Basic functionality test completed successfully!")
    print("\n📋 Next steps:")
    print("   1. Run full training: python scripts/train_and_evaluate.py")
    print("   2. Launch demo: streamlit run demo/streamlit_demo.py")
    print("   3. Run tests: pytest tests/")
    print("\n⚠️  Remember: This is for research/education only!")

if __name__ == "__main__":
    main()
