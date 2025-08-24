"""
Base model class for ML models with common functionality.
"""
import joblib
import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from src.utils.logger import get_logger

logger = get_logger(__name__)

class BaseModel(ABC):
    """Abstract base class for ML models."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self.is_trained = False
        self.metrics = {}
        logger.info(f"Initialized {model_name} model")
    
    @abstractmethod
    def _create_model(self):
        """Create the underlying ML model."""
        pass
    
    def train(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Train the model and return metrics."""
        logger.info(f"Training {self.model_name} model with {len(X)} samples")
        
        if self.model is None:
            self.model = self._create_model()
        
        # Train the model
        self.model.fit(X, y)
        self.is_trained = True
        
        # Calculate training metrics
        y_pred = self.model.predict(X)
        self.metrics = self._calculate_metrics(y, y_pred)
        
        logger.info(f"{self.model_name} training completed. R2 Score: {self.metrics['r2_score']:.4f}")
        return self.metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError(f"{self.model_name} model is not trained yet")
        
        logger.debug(f"Making predictions with {self.model_name} for {len(X)} samples")
        predictions = self.model.predict(X)
        return predictions
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate model performance."""
        if not self.is_trained:
            raise ValueError(f"{self.model_name} model is not trained yet")
        
        y_pred = self.predict(X)
        metrics = self._calculate_metrics(y, y_pred)
        
        logger.info(f"{self.model_name} evaluation - R2: {metrics['r2_score']:.4f}, RMSE: {metrics['rmse']:.4f}")
        return metrics
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate model performance metrics."""
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2_score': r2_score(y_true, y_pred)
        }
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        if not self.is_trained:
            raise ValueError(f"{self.model_name} model is not trained yet")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model': self.model,
            'model_name': self.model_name,
            'metrics': self.metrics,
            'is_trained': self.is_trained
        }, filepath)
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        data = joblib.load(filepath)
        self.model = data['model']
        self.model_name = data['model_name']
        self.metrics = data['metrics']
        self.is_trained = data['is_trained']
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Get feature importance if available."""
        if not self.is_trained:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            return dict(zip(range(len(self.model.feature_importances_)), 
                          self.model.feature_importances_))
        return None
