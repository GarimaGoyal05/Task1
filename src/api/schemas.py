"""
Pydantic schemas for API request/response models.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class PredictionRequest(BaseModel):
    """Request model for predictions."""
    features: Dict[str, float] = Field(..., description="Economic indicators for prediction")
    
    class Config:
        schema_extra = {
            "example": {
                "features": {
                    "inflation_rate": 2.5,
                    "unemployment_rate": 5.2,
                    "interest_rate": 3.0,
                    "trade_balance": 150.0,
                    "population": 330.0,
                    "currency_strength": 1.2
                }
            }
        }

class PredictionResponse(BaseModel):
    """Response model for predictions."""
    country: str
    prediction: float
    model_used: str
    confidence_interval: Optional[Dict[str, float]] = None
    timestamp: datetime
    
    class Config:
        schema_extra = {
            "example": {
                "country": "USA",
                "prediction": 2.8,
                "model_used": "RandomForest",
                "confidence_interval": {"lower": 2.1, "upper": 3.5},
                "timestamp": "2024-08-23T18:47:33"
            }
        }

class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse]
    summary: Dict[str, Any]
    
    class Config:
        schema_extra = {
            "example": {
                "predictions": [
                    {
                        "country": "USA",
                        "prediction": 2.8,
                        "model_used": "RandomForest",
                        "timestamp": "2024-08-23T18:47:33"
                    }
                ],
                "summary": {
                    "total_countries": 10,
                    "average_prediction": 2.5,
                    "model_accuracy": 0.85
                }
            }
        }

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: datetime
    version: str = "1.0.0"
    
class ModelInfo(BaseModel):
    """Model information response."""
    model_name: str
    is_trained: bool
    accuracy: Optional[float] = None
    last_trained: Optional[datetime] = None
