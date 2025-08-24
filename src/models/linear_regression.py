"""
Linear Regression model implementation.
"""
from sklearn.linear_model import LinearRegression
from src.models.base_model import BaseModel

class LinearRegressionModel(BaseModel):
    """Linear regression model."""
    
    def __init__(self):
        super().__init__("LinearRegression")
    
    def _create_model(self):
        """Create Linear Regression model."""
        return LinearRegression()
