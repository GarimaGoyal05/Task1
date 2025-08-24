# AI Business Solution - Economic Forecasting API

A comprehensive machine learning solution for economic forecasting with country-specific predictions.

## Features

- **REST API** with FastAPI for predictions
- **Multiple ML Models** with comparison capabilities
- **Comprehensive Unit Tests** with single-script execution
- **Performance Monitoring** with Prometheus metrics
- **Data Ingestion Automation** for real-time updates
- **EDA Visualizations** for data analysis
- **Docker Containerization** for easy deployment
- **Logging System** with structured logs

## Quick Start

### Using Docker (Recommended)
```bash
docker build -t ai-business-solution .
docker run -p 8000:8000 ai-business-solution
```

### Local Development
```bash
pip install -r requirements.txt
python -m uvicorn src.api.main:app --reload
```

## API Endpoints

- `GET /health` - Health check
- `POST /predict/{country}` - Get predictions for specific country
- `POST /predict/all` - Get predictions for all countries
- `GET /metrics` - Prometheus metrics

## Testing

Run all tests with a single command:
```bash
python run_tests.py
```

## Data Ingestion

Automated data ingestion:
```bash
python src/data/ingestion.py
```

## Project Structure

```
├── src/
│   ├── api/           # FastAPI application
│   ├── models/        # ML models
│   ├── data/          # Data processing
│   └── utils/         # Utilities
├── tests/             # Unit tests
├── notebooks/         # EDA notebooks
├── docker/            # Docker configuration
└── monitoring/        # Performance monitoring
```
