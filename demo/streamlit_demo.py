"""
Streamlit demo for Supply Chain Demand Forecasting.

Interactive demo simulating edge constraints and real-time inference.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import json
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.demand_forecasting import create_synthetic_demand_data, TensorFlowDemandForecaster
from utils.seeding import set_deterministic_seeds
from utils.evaluation import ModelEvaluator
from pipelines.data_pipeline import IoTDataSimulator, DemandDataPoint

# Page configuration
st.set_page_config(
    page_title="Supply Chain Demand Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="warning-box">
    <h4>⚠️ IMPORTANT DISCLAIMER</h4>
    <p><strong>This is a research and educational demonstration only.</strong></p>
    <p>This system is NOT intended for safety-critical applications or production use. 
    The models and predictions shown here are for demonstration purposes only and should 
    not be used for actual supply chain decisions without proper validation and testing.</p>
</div>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">📦 Supply Chain Demand Forecasting</h1>', unsafe_allow_html=True)
st.markdown("### Edge AI & IoT Demonstration")

# Sidebar configuration
st.sidebar.header("Configuration")

# Model selection
model_type = st.sidebar.selectbox(
    "Select Model Type",
    ["TensorFlow Baseline", "TensorFlow Edge-Optimized", "Random Forest", "Linear Regression"],
    index=0
)

# Simulation parameters
st.sidebar.subheader("Simulation Parameters")
num_samples = st.sidebar.slider("Number of Samples", 100, 2000, 1000)
noise_level = st.sidebar.slider("Noise Level", 0.01, 0.5, 0.1)
test_size = st.sidebar.slider("Test Set Size (%)", 10, 40, 20) / 100

# Edge constraints
st.sidebar.subheader("Edge Constraints")
max_inference_time = st.sidebar.slider("Max Inference Time (ms)", 10, 1000, 100)
max_model_size = st.sidebar.slider("Max Model Size (MB)", 1, 100, 50)
simulate_edge = st.sidebar.checkbox("Simulate Edge Constraints", value=True)

# Initialize session state
if 'model' not in st.session_state:
    st.session_state.model = None
if 'data' not in st.session_state:
    st.session_state.data = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None

@st.cache_data
def generate_data(n_samples: int, noise_level: float, random_seed: int = 42):
    """Generate synthetic demand data."""
    set_deterministic_seeds(random_seed)
    return create_synthetic_demand_data(
        n_samples=n_samples,
        noise_level=noise_level,
        random_seed=random_seed
    )

@st.cache_resource
def train_model(model_type: str, X_train: np.ndarray, y_train: np.ndarray):
    """Train the selected model."""
    set_deterministic_seeds(42)
    
    if model_type == "TensorFlow Baseline":
        model = TensorFlowDemandForecaster(
            hidden_units=[64, 32],
            dropout_rate=0.1,
            random_seed=42
        )
        model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)
        return model.model
    
    elif model_type == "TensorFlow Edge-Optimized":
        model = TensorFlowDemandForecaster(
            hidden_units=[16, 8],
            dropout_rate=0.1,
            random_seed=42
        )
        model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)
        return model.model
    
    elif model_type == "Random Forest":
        from sklearn.ensemble import RandomForestRegressor
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        return model
    
    elif model_type == "Linear Regression":
        from sklearn.linear_model import LinearRegression
        model = LinearRegression()
        model.fit(X_train, y_train)
        return model
    
    return None

def simulate_edge_inference(model, X_test, max_time_ms=100):
    """Simulate edge inference with timing constraints."""
    predictions = []
    inference_times = []
    
    for i in range(len(X_test)):
        start_time = time.time()
        
        # Simulate inference
        if hasattr(model, 'predict'):
            pred = model.predict(X_test[i:i+1])[0]
        else:
            pred = model.predict(X_test[i:i+1])[0]
        
        end_time = time.time()
        inference_time_ms = (end_time - start_time) * 1000
        
        # Simulate edge constraints
        if inference_time_ms > max_time_ms:
            # Simulate timeout or degraded performance
            pred = pred * 0.8  # Degraded prediction
        
        predictions.append(pred)
        inference_times.append(inference_time_ms)
    
    return np.array(predictions), np.array(inference_times)

def main():
    """Main demo function."""
    
    # Generate data
    with st.spinner("Generating synthetic demand data..."):
        X, y = generate_data(num_samples, noise_level)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    # Train model
    with st.spinner(f"Training {model_type} model..."):
        model = train_model(model_type, X_train, y_train)
        st.session_state.model = model
    
    # Make predictions
    with st.spinner("Making predictions..."):
        if simulate_edge:
            predictions, inference_times = simulate_edge_inference(
                model, X_test, max_inference_time
            )
        else:
            predictions = model.predict(X_test)
            inference_times = np.full(len(X_test), 10)  # Default timing
        
        st.session_state.predictions = predictions
        st.session_state.inference_times = inference_times
    
    # Calculate metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)
    
    st.session_state.metrics = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R²": r2,
        "Mean Inference Time (ms)": np.mean(inference_times),
        "Max Inference Time (ms)": np.max(inference_times)
    }
    
    # Display results
    display_results(X_test, y_test, predictions, inference_times)

def display_results(X_test, y_test, predictions, inference_times):
    """Display results and visualizations."""
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("MAE", f"{st.session_state.metrics['MAE']:.2f}")
    with col2:
        st.metric("RMSE", f"{st.session_state.metrics['RMSE']:.2f}")
    with col3:
        st.metric("R²", f"{st.session_state.metrics['R²']:.3f}")
    with col4:
        st.metric("Avg Inference Time", f"{st.session_state.metrics['Mean Inference Time (ms)']:.1f}ms")
    
    # Edge performance metrics
    if simulate_edge:
        st.subheader("Edge Performance Metrics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Max Inference Time", f"{st.session_state.metrics['Max Inference Time (ms)']:.1f}ms")
        with col2:
            fps = 1000 / st.session_state.metrics['Mean Inference Time (ms)']
            st.metric("Throughput (FPS)", f"{fps:.1f}")
        with col3:
            constraint_violations = np.sum(inference_times > max_inference_time)
            st.metric("Constraint Violations", f"{constraint_violations}/{len(inference_times)}")
    
    # Visualizations
    st.subheader("Predictions vs Actual")
    
    # Create prediction plot
    fig = go.Figure()
    
    # Add actual values
    fig.add_trace(go.Scatter(
        x=list(range(len(y_test))),
        y=y_test,
        mode='lines+markers',
        name='Actual Demand',
        line=dict(color='blue', width=2),
        marker=dict(size=4)
    ))
    
    # Add predictions
    fig.add_trace(go.Scatter(
        x=list(range(len(predictions))),
        y=predictions,
        mode='lines+markers',
        name='Predicted Demand',
        line=dict(color='red', width=2),
        marker=dict(size=4)
    ))
    
    fig.update_layout(
        title="Demand Forecasting Results",
        xaxis_title="Sample Index",
        yaxis_title="Demand (units)",
        height=400,
        showlegend=True
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Scatter plot
    st.subheader("Prediction Accuracy")
    
    fig_scatter = go.Figure()
    
    fig_scatter.add_trace(go.Scatter(
        x=y_test,
        y=predictions,
        mode='markers',
        name='Predictions',
        marker=dict(
            color=inference_times,
            colorscale='Viridis',
            size=8,
            colorbar=dict(title="Inference Time (ms)")
        )
    ))
    
    # Add perfect prediction line
    min_val = min(y_test.min(), predictions.min())
    max_val = max(y_test.max(), predictions.max())
    fig_scatter.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        name='Perfect Prediction',
        line=dict(color='red', dash='dash')
    ))
    
    fig_scatter.update_layout(
        title="Predicted vs Actual Demand",
        xaxis_title="Actual Demand",
        yaxis_title="Predicted Demand",
        height=400
    )
    
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    # Inference time distribution
    st.subheader("Inference Time Distribution")
    
    fig_hist = px.histogram(
        x=inference_times,
        nbins=20,
        title="Inference Time Distribution",
        labels={'x': 'Inference Time (ms)', 'y': 'Frequency'}
    )
    
    if simulate_edge:
        fig_hist.add_vline(
            x=max_inference_time,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Constraint: {max_inference_time}ms"
        )
    
    st.plotly_chart(fig_hist, use_container_width=True)
    
    # Feature importance (for tree-based models)
    if model_type in ["Random Forest"]:
        st.subheader("Feature Importance")
        
        if hasattr(st.session_state.model, 'feature_importances_'):
            feature_names = ['Past Week Demand', 'Days Since Restock', 'Current Stock', 'Promotion']
            importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': st.session_state.model.feature_importances_
            }).sort_values('Importance', ascending=True)
            
            fig_bar = px.bar(
                importance_df,
                x='Importance',
                y='Feature',
                orientation='h',
                title="Feature Importance"
            )
            
            st.plotly_chart(fig_bar, use_container_width=True)
    
    # Real-time simulation
    st.subheader("Real-Time Simulation")
    
    if st.button("Start Real-Time Simulation"):
        simulate_realtime()

def simulate_realtime():
    """Simulate real-time demand forecasting."""
    st.info("Starting real-time simulation...")
    
    # Create placeholder for real-time plot
    placeholder = st.empty()
    
    # Initialize data
    simulator = IoTDataSimulator()
    data_points = []
    predictions = []
    timestamps = []
    
    # Simulate 50 data points
    for i in range(50):
        # Generate new data point
        data_point = simulator.generate_data_point()
        
        # Make prediction
        features = np.array([[
            data_point.past_week_demand,
            data_point.days_since_restock,
            data_point.current_stock,
            float(data_point.promotion)
        ]])
        
        pred = st.session_state.model.predict(features)[0]
        
        # Store data
        data_points.append(data_point.past_week_demand)
        predictions.append(pred)
        timestamps.append(i)
        
        # Update plot
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=data_points,
            mode='lines+markers',
            name='Actual Demand',
            line=dict(color='blue')
        ))
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=predictions,
            mode='lines+markers',
            name='Predicted Demand',
            line=dict(color='red')
        ))
        
        fig.update_layout(
            title="Real-Time Demand Forecasting",
            xaxis_title="Time Step",
            yaxis_title="Demand (units)",
            height=300
        )
        
        placeholder.plotly_chart(fig, use_container_width=True)
        
        # Small delay to simulate real-time
        time.sleep(0.1)
    
    st.success("Real-time simulation completed!")

# Run the demo
if __name__ == "__main__":
    main()
