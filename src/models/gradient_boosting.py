"""
Gradient Boosting model implementation.
"""
from sklearn.ensemble import GradientBoostingRegressor
from src.models.base_model import BaseModel

class GradientBoostingModel(BaseModel):
    """Gradient Boosting regression model."""
    
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1, random_state: int = 42):
        super().__init__("GradientBoosting")
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
    
    def _create_model(self):
        """Create Gradient Boosting model."""
        return GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            random_state=self.random_state
        )
