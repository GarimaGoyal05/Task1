"""
Random Forest model implementation.
"""
from sklearn.ensemble import RandomForestRegressor
from src.models.base_model import BaseModel

class RandomForestModel(BaseModel):
    """Random Forest regression model."""
    
    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        super().__init__("RandomForest")
        self.n_estimators = n_estimators
        self.random_state = random_state
    
    def _create_model(self):
        """Create Random Forest model."""
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1
        )
