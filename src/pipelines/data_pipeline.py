"""
Data pipeline for supply chain demand forecasting.

Handles data ingestion, preprocessing, and streaming for IoT sensors
and supply chain systems.
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import AsyncGenerator, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class DemandDataPoint:
    """
    Data point for demand forecasting.
    
    Represents a single observation of supply chain metrics.
    """
    timestamp: datetime
    past_week_demand: int
    days_since_restock: int
    current_stock: int
    promotion: bool
    product_id: str
    warehouse_id: str
    region: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        data = asdict(self)
        data['timestamp'] = self.timestamp.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict) -> "DemandDataPoint":
        """Create from dictionary."""
        data['timestamp'] = datetime.fromisoformat(data['timestamp'])
        return cls(**data)


class DataPreprocessor:
    """
    Data preprocessing utilities for demand forecasting.
    """
    
    def __init__(self, normalize: bool = True):
        """
        Initialize preprocessor.
        
        Args:
            normalize: Whether to normalize features
        """
        self.normalize = normalize
        self.scaler = None
        self.feature_stats = None
        
    def fit(self, data: List[DemandDataPoint]) -> "DataPreprocessor":
        """
        Fit preprocessor on training data.
        
        Args:
            data: List of training data points
            
        Returns:
            Self for method chaining
        """
        features = self._extract_features(data)
        
        if self.normalize:
            from sklearn.preprocessing import StandardScaler
            self.scaler = StandardScaler()
            self.scaler.fit(features)
        
        # Calculate feature statistics
        self.feature_stats = {
            'mean': np.mean(features, axis=0),
            'std': np.std(features, axis=0),
            'min': np.min(features, axis=0),
            'max': np.max(features, axis=0)
        }
        
        return self
    
    def transform(self, data: List[DemandDataPoint]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform data points to feature matrix and targets.
        
        Args:
            data: List of data points
            
        Returns:
            Tuple of (features, targets)
        """
        features = self._extract_features(data)
        targets = self._extract_targets(data)
        
        if self.normalize and self.scaler is not None:
            features = self.scaler.transform(features)
            
        return features, targets
    
    def _extract_features(self, data: List[DemandDataPoint]) -> np.ndarray:
        """Extract features from data points."""
        features = []
        for point in data:
            features.append([
                point.past_week_demand,
                point.days_since_restock,
                point.current_stock,
                float(point.promotion)
            ])
        return np.array(features)
    
    def _extract_targets(self, data: List[DemandDataPoint]) -> np.ndarray:
        """Extract targets from data points."""
        # For synthetic data, we'll generate targets based on features
        features = self._extract_features(data)
        
        # Generate realistic demand based on features
        targets = []
        for feature_row in features:
            past_demand, days_restock, current_stock, promotion = feature_row
            
            # Base demand calculation
            base_demand = past_demand * (1.1 + 0.2 * promotion)
            stock_factor = np.clip(current_stock / 100.0, 0.5, 1.5)
            time_factor = np.clip(days_restock / 15.0, 0.8, 1.2)
            
            next_demand = base_demand * stock_factor * time_factor
            next_demand += np.random.normal(0, 0.1 * base_demand)
            next_demand = max(0, next_demand)  # Ensure non-negative
            
            targets.append(next_demand)
        
        return np.array(targets)


class IoTDataSimulator:
    """
    Simulates IoT sensor data for supply chain monitoring.
    """
    
    def __init__(
        self,
        warehouse_ids: List[str] = None,
        product_ids: List[str] = None,
        regions: List[str] = None
    ):
        """
        Initialize IoT simulator.
        
        Args:
            warehouse_ids: List of warehouse identifiers
            product_ids: List of product identifiers
            regions: List of regions
        """
        self.warehouse_ids = warehouse_ids or ["WH001", "WH002", "WH003"]
        self.product_ids = product_ids or ["PROD001", "PROD002", "PROD003"]
        self.regions = regions or ["North", "South", "East", "West"]
        
    def generate_data_point(self) -> DemandDataPoint:
        """
        Generate a synthetic data point.
        
        Returns:
            Synthetic demand data point
        """
        return DemandDataPoint(
            timestamp=datetime.now(),
            past_week_demand=np.random.randint(10, 200),
            days_since_restock=np.random.randint(1, 30),
            current_stock=np.random.randint(0, 300),
            promotion=np.random.choice([True, False]),
            product_id=np.random.choice(self.product_ids),
            warehouse_id=np.random.choice(self.warehouse_ids),
            region=np.random.choice(self.regions)
        )
    
    async def stream_data(
        self,
        interval: float = 1.0,
        max_points: Optional[int] = None
    ) -> AsyncGenerator[DemandDataPoint, None]:
        """
        Stream synthetic data points.
        
        Args:
            interval: Time interval between data points (seconds)
            max_points: Maximum number of points to generate
            
        Yields:
            DemandDataPoint objects
        """
        count = 0
        while max_points is None or count < max_points:
            yield self.generate_data_point()
            count += 1
            await asyncio.sleep(interval)


class MQTTDataPublisher:
    """
    MQTT publisher for IoT data streaming.
    """
    
    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        topic_prefix: str = "supply_chain"
    ):
        """
        Initialize MQTT publisher.
        
        Args:
            broker_host: MQTT broker hostname
            broker_port: MQTT broker port
            topic_prefix: Topic prefix for messages
        """
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic_prefix = topic_prefix
        self.client = None
        
    def connect(self) -> None:
        """Connect to MQTT broker."""
        self.client = mqtt.Client()
        self.client.connect(self.broker_host, self.broker_port, 60)
        self.client.loop_start()
        logger.info(f"Connected to MQTT broker at {self.broker_host}:{self.broker_port}")
    
    def disconnect(self) -> None:
        """Disconnect from MQTT broker."""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
            logger.info("Disconnected from MQTT broker")
    
    def publish_data_point(self, data_point: DemandDataPoint) -> None:
        """
        Publish a data point to MQTT.
        
        Args:
            data_point: Data point to publish
        """
        if not self.client:
            raise RuntimeError("MQTT client not connected")
        
        topic = f"{self.topic_prefix}/demand/{data_point.warehouse_id}/{data_point.product_id}"
        message = json.dumps(data_point.to_dict())
        
        self.client.publish(topic, message)
        logger.debug(f"Published data point to topic {topic}")


class MQTTDataSubscriber:
    """
    MQTT subscriber for IoT data collection.
    """
    
    def __init__(
        self,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        topic_pattern: str = "supply_chain/demand/+/+"
    ):
        """
        Initialize MQTT subscriber.
        
        Args:
            broker_host: MQTT broker hostname
            broker_port: MQTT broker port
            topic_pattern: Topic pattern to subscribe to
        """
        self.broker_host = broker_host
        self.broker_port = broker_port
        self.topic_pattern = topic_pattern
        self.client = None
        self.data_buffer = []
        
    def connect(self) -> None:
        """Connect to MQTT broker."""
        self.client = mqtt.Client()
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.connect(self.broker_host, self.broker_port, 60)
        self.client.loop_start()
        logger.info(f"Connected to MQTT broker at {self.broker_host}:{self.broker_port}")
    
    def disconnect(self) -> None:
        """Disconnect from MQTT broker."""
        if self.client:
            self.client.loop_stop()
            self.client.disconnect()
            logger.info("Disconnected from MQTT broker")
    
    def _on_connect(self, client, userdata, flags, rc):
        """Callback for MQTT connection."""
        if rc == 0:
            client.subscribe(self.topic_pattern)
            logger.info(f"Subscribed to topic pattern: {self.topic_pattern}")
        else:
            logger.error(f"Failed to connect to MQTT broker: {rc}")
    
    def _on_message(self, client, userdata, msg):
        """Callback for MQTT messages."""
        try:
            data = json.loads(msg.payload.decode())
            data_point = DemandDataPoint.from_dict(data)
            self.data_buffer.append(data_point)
            logger.debug(f"Received data point: {data_point.product_id}")
        except Exception as e:
            logger.error(f"Error processing MQTT message: {e}")
    
    def get_latest_data(self, limit: int = 100) -> List[DemandDataPoint]:
        """
        Get latest data points from buffer.
        
        Args:
            limit: Maximum number of points to return
            
        Returns:
            List of latest data points
        """
        return self.data_buffer[-limit:] if self.data_buffer else []
    
    def clear_buffer(self) -> None:
        """Clear the data buffer."""
        self.data_buffer.clear()


class DataPipeline:
    """
    Main data pipeline for supply chain demand forecasting.
    """
    
    def __init__(
        self,
        preprocessor: DataPreprocessor,
        mqtt_publisher: Optional[MQTTDataPublisher] = None,
        mqtt_subscriber: Optional[MQTTDataSubscriber] = None
    ):
        """
        Initialize data pipeline.
        
        Args:
            preprocessor: Data preprocessor
            mqtt_publisher: MQTT publisher (optional)
            mqtt_subscriber: MQTT subscriber (optional)
        """
        self.preprocessor = preprocessor
        self.mqtt_publisher = mqtt_publisher
        self.mqtt_subscriber = mqtt_subscriber
        self.data_simulator = IoTDataSimulator()
        
    async def run_streaming_pipeline(
        self,
        duration_minutes: int = 10,
        publish_interval: float = 1.0
    ) -> None:
        """
        Run the streaming data pipeline.
        
        Args:
            duration_minutes: Duration to run pipeline (minutes)
            publish_interval: Interval between data publications (seconds)
        """
        logger.info(f"Starting streaming pipeline for {duration_minutes} minutes")
        
        # Connect MQTT if available
        if self.mqtt_publisher:
            self.mqtt_publisher.connect()
        
        if self.mqtt_subscriber:
            self.mqtt_subscriber.connect()
        
        try:
            # Run for specified duration
            end_time = datetime.now() + timedelta(minutes=duration_minutes)
            
            async for data_point in self.data_simulator.stream_data(
                interval=publish_interval,
                max_points=None
            ):
                if datetime.now() >= end_time:
                    break
                
                # Publish data point
                if self.mqtt_publisher:
                    self.mqtt_publisher.publish_data_point(data_point)
                
                logger.debug(f"Processed data point: {data_point.product_id}")
                
        finally:
            # Cleanup
            if self.mqtt_publisher:
                self.mqtt_publisher.disconnect()
            
            if self.mqtt_subscriber:
                self.mqtt_subscriber.disconnect()
        
        logger.info("Streaming pipeline completed")
    
    def collect_training_data(
        self,
        num_points: int = 1000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Collect training data for model training.
        
        Args:
            num_points: Number of data points to collect
            
        Returns:
            Tuple of (features, targets)
        """
        logger.info(f"Collecting {num_points} training data points")
        
        # Generate synthetic data
        data_points = []
        for _ in range(num_points):
            data_points.append(self.data_simulator.generate_data_point())
        
        # Transform data
        features, targets = self.preprocessor.transform(data_points)
        
        logger.info(f"Collected training data: {features.shape[0]} samples, {features.shape[1]} features")
        return features, targets
