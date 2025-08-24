"""
Automated data ingestion for economic data.
"""
import pandas as pd
import numpy as np
import requests
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime, timedelta
from src.utils.logger import get_logger

logger = get_logger(__name__)

class DataIngestion:
    """Automated data ingestion system."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.countries = ['USA', 'CHN', 'JPN', 'DEU', 'GBR', 'FRA', 'IND', 'ITA', 'BRA', 'CAN']
        logger.info("Data ingestion system initialized")
    
    def generate_synthetic_data(self, num_years: int = 10) -> pd.DataFrame:
        """Generate synthetic economic data for demonstration."""
        logger.info(f"Generating synthetic data for {num_years} years")
        
        # Generate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=num_years * 365)
        date_range = pd.date_range(start=start_date, end=end_date, freq='Q')  # Quarterly data
        
        data = []
        
        for country in self.countries:
            # Base values for each country (simulated)
            base_gdp = np.random.uniform(1000, 50000)  # GDP per capita
            base_inflation = np.random.uniform(1, 5)   # Base inflation rate
            base_unemployment = np.random.uniform(3, 12)  # Base unemployment rate
            
            for date in date_range:
                # Add some trend and seasonality
                years_from_start = (date - start_date).days / 365.25
                trend = 0.02 * years_from_start  # 2% annual growth trend
                seasonal = 0.01 * np.sin(2 * np.pi * years_from_start)  # Seasonal variation
                noise = np.random.normal(0, 0.05)  # Random noise
                
                # Calculate economic indicators
                gdp_growth = base_inflation + trend + seasonal + noise
                inflation_rate = max(0, base_inflation + 0.5 * noise)
                unemployment_rate = max(0, base_unemployment + 2 * noise)
                
                # Additional features
                interest_rate = max(0, inflation_rate + np.random.normal(1, 0.5))
                trade_balance = np.random.normal(0, 1000)  # Trade balance in billions
                
                data.append({
                    'date': date,
                    'country': country,
                    'gdp_growth': gdp_growth,
                    'inflation_rate': inflation_rate,
                    'unemployment_rate': unemployment_rate,
                    'interest_rate': interest_rate,
                    'trade_balance': trade_balance,
                    'population': np.random.uniform(10, 1400),  # Population in millions
                    'currency_strength': np.random.uniform(0.5, 2.0)  # Relative currency strength
                })
        
        df = pd.DataFrame(data)
        logger.info(f"Generated {len(df)} data points for {len(self.countries)} countries")
        return df
    
    def fetch_real_data(self) -> Optional[pd.DataFrame]:
        """Fetch real economic data from external APIs (placeholder)."""
        logger.info("Attempting to fetch real economic data")
        
        # This is a placeholder for real API integration
        # In a real implementation, you would integrate with APIs like:
        # - World Bank API
        # - IMF API
        # - OECD API
        # - Federal Reserve Economic Data (FRED)
        
        try:
            # Placeholder for real API call
            # response = requests.get("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.KD.ZG")
            # For now, we'll use synthetic data
            logger.warning("Real data API not implemented, using synthetic data")
            return self.generate_synthetic_data()
            
        except Exception as e:
            logger.error(f"Failed to fetch real data: {str(e)}")
            logger.info("Falling back to synthetic data generation")
            return self.generate_synthetic_data()
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Preprocess the raw data for ML models."""
        logger.info("Preprocessing data")
        
        # Sort by country and date
        df = df.sort_values(['country', 'date']).reset_index(drop=True)
        
        # Create lag features
        for col in ['gdp_growth', 'inflation_rate', 'unemployment_rate']:
            df[f'{col}_lag1'] = df.groupby('country')[col].shift(1)
            df[f'{col}_lag2'] = df.groupby('country')[col].shift(2)
        
        # Create moving averages
        for col in ['gdp_growth', 'inflation_rate']:
            df[f'{col}_ma3'] = df.groupby('country')[col].rolling(window=3, min_periods=1).mean().reset_index(0, drop=True)
        
        # Create year and quarter features
        df['year'] = df['date'].dt.year
        df['quarter'] = df['date'].dt.quarter
        
        # Encode country as categorical
        df['country_encoded'] = pd.Categorical(df['country']).codes
        
        # Drop rows with NaN values
        initial_rows = len(df)
        df = df.dropna()
        final_rows = len(df)
        
        logger.info(f"Preprocessing complete. Rows: {initial_rows} -> {final_rows}")
        return df
    
    def save_data(self, df: pd.DataFrame, filename: str = "economic_data.csv"):
        """Save processed data to file."""
        filepath = self.data_dir / filename
        df.to_csv(filepath, index=False)
        logger.info(f"Data saved to {filepath}")
        return filepath
    
    def load_data(self, filename: str = "economic_data.csv") -> pd.DataFrame:
        """Load data from file."""
        filepath = self.data_dir / filename
        if not filepath.exists():
            logger.warning(f"Data file {filepath} not found, generating new data")
            return self.ingest_and_process()
        
        df = pd.read_csv(filepath)
        df['date'] = pd.to_datetime(df['date'])
        logger.info(f"Loaded {len(df)} rows from {filepath}")
        return df
    
    def ingest_and_process(self) -> pd.DataFrame:
        """Complete data ingestion and processing pipeline."""
        logger.info("Starting data ingestion and processing pipeline")
        
        # Fetch raw data
        raw_data = self.fetch_real_data()
        if raw_data is None:
            raise ValueError("Failed to fetch data")
        
        # Preprocess data
        processed_data = self.preprocess_data(raw_data)
        
        # Save processed data
        self.save_data(processed_data)
        
        logger.info("Data ingestion and processing pipeline completed")
        return processed_data

def main():
    """Main function for running data ingestion as a script."""
    ingestion = DataIngestion()
    data = ingestion.ingest_and_process()
    print(f"Data ingestion completed. Generated {len(data)} rows of data.")
    print(f"Countries: {data['country'].unique()}")
    print(f"Date range: {data['date'].min()} to {data['date'].max()}")

if __name__ == "__main__":
    main()
