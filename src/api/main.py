"""
FastAPI main application for economic forecasting API.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import PlainTextResponse
from datetime import datetime
import pandas as pd
import numpy as np
from typing import Dict, List
import asyncio
from pathlib import Path

from src.api.schemas import (
    PredictionRequest, PredictionResponse, BatchPredictionResponse, 
    HealthResponse, ModelInfo
)
from src.models.model_comparison import ModelComparison, create_default_models
from src.data.ingestion import DataIngestion
from src.utils.logger import get_logger
from src.utils.monitoring import performance_monitor, monitor_performance

logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Economic Forecasting API",
    description="AI-powered economic forecasting with country-specific predictions",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Global variables
model_comparison = None
trained_models = {}
data_ingestion = DataIngestion()

@app.on_event("startup")
async def startup_event():
    """Initialize models and data on startup."""
    global model_comparison, trained_models
    
    logger.info("Starting up Economic Forecasting API")
    
    try:
        # Load or generate data
        data = data_ingestion.load_data()
        
        # Prepare features and target
        feature_columns = [
            'inflation_rate', 'unemployment_rate', 'interest_rate', 
            'trade_balance', 'population', 'currency_strength',
            'gdp_growth_lag1', 'inflation_rate_lag1', 'unemployment_rate_lag1',
            'gdp_growth_ma3', 'inflation_rate_ma3', 'year', 'quarter', 'country_encoded'
        ]
        
        # Filter available columns
        available_features = [col for col in feature_columns if col in data.columns]
        X = data[available_features]
        y = data['gdp_growth']
        
        # Split data
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Initialize and train models
        model_comparison = ModelComparison()
        models = create_default_models()
        
        for model in models:
            model_comparison.add_model(model)
        
        # Train and compare models
        results = model_comparison.compare_models(X_train, y_train, X_test, y_test)
        
        # Store trained models
        for name, result in results.items():
            trained_models[name] = result['model']
            performance_monitor.update_model_accuracy(name, result['test_metrics']['r2_score'])
        
        # Create comparison visualization
        model_comparison.create_comparison_plot()
        
        logger.info(f"Startup completed. Best model: {model_comparison.best_model.model_name}")
        
    except Exception as e:
        logger.error(f"Startup failed: {str(e)}")
        raise

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(),
        version="1.0.0"
    )

@app.get("/metrics", response_class=PlainTextResponse)
async def get_metrics():
    """Prometheus metrics endpoint."""
    return performance_monitor.get_metrics()

@app.get("/models", response_model=List[ModelInfo])
async def get_models():
    """Get information about available models."""
    model_info = []
    for name, model in trained_models.items():
        accuracy = model.metrics.get('r2_score') if hasattr(model, 'metrics') else None
        model_info.append(ModelInfo(
            model_name=name,
            is_trained=model.is_trained,
            accuracy=accuracy,
            last_trained=datetime.now()  # Placeholder
        ))
    return model_info

@app.post("/predict/{country}", response_model=PredictionResponse)
@monitor_performance("/predict/{country}")
async def predict_country(country: str, request: PredictionRequest):
    """Get GDP growth prediction for a specific country."""
    if not model_comparison or not model_comparison.best_model:
        raise HTTPException(status_code=503, detail="Models not ready")
    
    try:
        # Convert country to country code
        country_upper = country.upper()
        countries = ['USA', 'CHN', 'JPN', 'DEU', 'GBR', 'FRA', 'IND', 'ITA', 'BRA', 'CAN']
        
        if country_upper not in countries:
            raise HTTPException(status_code=400, detail=f"Country {country} not supported")
        
        country_encoded = countries.index(country_upper)
        
        # Prepare features
        features = request.features.copy()
        features['country_encoded'] = country_encoded
        features['year'] = datetime.now().year
        features['quarter'] = (datetime.now().month - 1) // 3 + 1
        
        # Add lag and moving average features (using current values as approximation)
        features['gdp_growth_lag1'] = features.get('gdp_growth_lag1', 2.0)
        features['inflation_rate_lag1'] = features.get('inflation_rate_lag1', features['inflation_rate'])
        features['unemployment_rate_lag1'] = features.get('unemployment_rate_lag1', features['unemployment_rate'])
        features['gdp_growth_ma3'] = features.get('gdp_growth_ma3', 2.0)
        features['inflation_rate_ma3'] = features.get('inflation_rate_ma3', features['inflation_rate'])
        
        # Create feature vector
        feature_order = [
            'inflation_rate', 'unemployment_rate', 'interest_rate', 
            'trade_balance', 'population', 'currency_strength',
            'gdp_growth_lag1', 'inflation_rate_lag1', 'unemployment_rate_lag1',
            'gdp_growth_ma3', 'inflation_rate_ma3', 'year', 'quarter', 'country_encoded'
        ]
        
        X = pd.DataFrame([features])[feature_order]
        
        # Make prediction
        prediction = model_comparison.best_model.predict(X)[0]
        
        # Track prediction
        performance_monitor.track_prediction(model_comparison.best_model.model_name, country_upper)
        
        logger.info(f"Prediction made for {country_upper}: {prediction:.4f}")
        
        return PredictionResponse(
            country=country_upper,
            prediction=float(prediction),
            model_used=model_comparison.best_model.model_name,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Prediction failed for {country}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/all", response_model=BatchPredictionResponse)
@monitor_performance("/predict/all")
async def predict_all_countries(request: PredictionRequest):
    """Get GDP growth predictions for all supported countries."""
    if not model_comparison or not model_comparison.best_model:
        raise HTTPException(status_code=503, detail="Models not ready")
    
    try:
        countries = ['USA', 'CHN', 'JPN', 'DEU', 'GBR', 'FRA', 'IND', 'ITA', 'BRA', 'CAN']
        predictions = []
        
        for i, country in enumerate(countries):
            # Prepare features for each country
            features = request.features.copy()
            features['country_encoded'] = i
            features['year'] = datetime.now().year
            features['quarter'] = (datetime.now().month - 1) // 3 + 1
            
            # Add lag and moving average features
            features['gdp_growth_lag1'] = features.get('gdp_growth_lag1', 2.0)
            features['inflation_rate_lag1'] = features.get('inflation_rate_lag1', features['inflation_rate'])
            features['unemployment_rate_lag1'] = features.get('unemployment_rate_lag1', features['unemployment_rate'])
            features['gdp_growth_ma3'] = features.get('gdp_growth_ma3', 2.0)
            features['inflation_rate_ma3'] = features.get('inflation_rate_ma3', features['inflation_rate'])
            
            # Create feature vector
            feature_order = [
                'inflation_rate', 'unemployment_rate', 'interest_rate', 
                'trade_balance', 'population', 'currency_strength',
                'gdp_growth_lag1', 'inflation_rate_lag1', 'unemployment_rate_lag1',
                'gdp_growth_ma3', 'inflation_rate_ma3', 'year', 'quarter', 'country_encoded'
            ]
            
            X = pd.DataFrame([features])[feature_order]
            
            # Make prediction
            prediction = model_comparison.best_model.predict(X)[0]
            
            predictions.append(PredictionResponse(
                country=country,
                prediction=float(prediction),
                model_used=model_comparison.best_model.model_name,
                timestamp=datetime.now()
            ))
            
            # Track prediction
            performance_monitor.track_prediction(model_comparison.best_model.model_name, country)
        
        # Calculate summary statistics
        prediction_values = [p.prediction for p in predictions]
        summary = {
            "total_countries": len(countries),
            "average_prediction": float(np.mean(prediction_values)),
            "min_prediction": float(np.min(prediction_values)),
            "max_prediction": float(np.max(prediction_values)),
            "model_accuracy": model_comparison.best_model.metrics.get('r2_score', 0.0)
        }
        
        logger.info(f"Batch predictions completed for {len(countries)} countries")
        
        return BatchPredictionResponse(
            predictions=predictions,
            summary=summary
        )
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/retrain")
@monitor_performance("/retrain")
async def retrain_models(background_tasks: BackgroundTasks):
    """Retrain models with latest data."""
    background_tasks.add_task(retrain_models_background)
    return {"message": "Model retraining started in background"}

async def retrain_models_background():
    """Background task to retrain models."""
    global model_comparison, trained_models
    
    try:
        logger.info("Starting model retraining")
        
        # Refresh data
        data = data_ingestion.ingest_and_process()
        
        # Prepare features and target
        feature_columns = [
            'inflation_rate', 'unemployment_rate', 'interest_rate', 
            'trade_balance', 'population', 'currency_strength',
            'gdp_growth_lag1', 'inflation_rate_lag1', 'unemployment_rate_lag1',
            'gdp_growth_ma3', 'inflation_rate_ma3', 'year', 'quarter', 'country_encoded'
        ]
        
        available_features = [col for col in feature_columns if col in data.columns]
        X = data[available_features]
        y = data['gdp_growth']
        
        # Split data
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Retrain models
        model_comparison = ModelComparison()
        models = create_default_models()
        
        for model in models:
            model_comparison.add_model(model)
        
        results = model_comparison.compare_models(X_train, y_train, X_test, y_test)
        
        # Update trained models
        for name, result in results.items():
            trained_models[name] = result['model']
            performance_monitor.update_model_accuracy(name, result['test_metrics']['r2_score'])
        
        # Create new comparison visualization
        model_comparison.create_comparison_plot()
        
        logger.info("Model retraining completed successfully")
        
    except Exception as e:
        logger.error(f"Model retraining failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
