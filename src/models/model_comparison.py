"""
Model comparison utilities for evaluating multiple models.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
from pathlib import Path
from src.models.base_model import BaseModel
from src.models.random_forest import RandomForestModel
from src.models.linear_regression import LinearRegressionModel
from src.models.gradient_boosting import GradientBoostingModel
from src.utils.logger import get_logger

logger = get_logger(__name__)

class ModelComparison:
    """Compare multiple ML models and select the best one."""
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model = None
        logger.info("Model comparison initialized")
    
    def add_model(self, model: BaseModel):
        """Add a model to comparison."""
        self.models[model.model_name] = model
        logger.info(f"Added {model.model_name} to comparison")
    
    def compare_models(self, X_train: pd.DataFrame, y_train: pd.Series, 
                      X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """Train and compare all models."""
        logger.info(f"Comparing {len(self.models)} models")
        
        for name, model in self.models.items():
            logger.info(f"Training {name}")
            
            # Train model
            train_metrics = model.train(X_train, y_train)
            
            # Evaluate on test set
            test_metrics = model.evaluate(X_test, y_test)
            
            self.results[name] = {
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'model': model
            }
        
        # Find best model based on test R2 score
        best_model_name = max(self.results.keys(), 
                             key=lambda x: self.results[x]['test_metrics']['r2_score'])
        self.best_model = self.results[best_model_name]['model']
        
        logger.info(f"Best model: {best_model_name} with R2 score: {self.results[best_model_name]['test_metrics']['r2_score']:.4f}")
        return self.results
    
    def create_comparison_plot(self, save_path: str = "models/model_comparison.png"):
        """Create visualization comparing model performance."""
        if not self.results:
            raise ValueError("No models have been compared yet")
        
        # Prepare data for plotting
        models = list(self.results.keys())
        train_r2 = [self.results[model]['train_metrics']['r2_score'] for model in models]
        test_r2 = [self.results[model]['test_metrics']['r2_score'] for model in models]
        train_rmse = [self.results[model]['train_metrics']['rmse'] for model in models]
        test_rmse = [self.results[model]['test_metrics']['rmse'] for model in models]
        
        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # R2 Score comparison
        x = np.arange(len(models))
        width = 0.35
        
        ax1.bar(x - width/2, train_r2, width, label='Train R2', alpha=0.8)
        ax1.bar(x + width/2, test_r2, width, label='Test R2', alpha=0.8)
        ax1.set_xlabel('Models')
        ax1.set_ylabel('R2 Score')
        ax1.set_title('R2 Score Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(models, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # RMSE comparison
        ax2.bar(x - width/2, train_rmse, width, label='Train RMSE', alpha=0.8)
        ax2.bar(x + width/2, test_rmse, width, label='Test RMSE', alpha=0.8)
        ax2.set_xlabel('Models')
        ax2.set_ylabel('RMSE')
        ax2.set_title('RMSE Comparison')
        ax2.set_xticks(x)
        ax2.set_xticklabels(models, rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Model performance heatmap
        metrics_data = []
        for model in models:
            metrics_data.append([
                self.results[model]['test_metrics']['r2_score'],
                self.results[model]['test_metrics']['rmse'],
                self.results[model]['test_metrics']['mae']
            ])
        
        metrics_df = pd.DataFrame(metrics_data, 
                                 index=models, 
                                 columns=['R2 Score', 'RMSE', 'MAE'])
        
        # Normalize metrics for heatmap (higher is better for R2, lower is better for RMSE/MAE)
        normalized_df = metrics_df.copy()
        normalized_df['RMSE'] = 1 / (1 + normalized_df['RMSE'])  # Invert RMSE
        normalized_df['MAE'] = 1 / (1 + normalized_df['MAE'])    # Invert MAE
        
        sns.heatmap(normalized_df, annot=True, cmap='RdYlGn', ax=ax3, fmt='.3f')
        ax3.set_title('Model Performance Heatmap (Normalized)')
        
        # Best model highlight
        best_model_name = self.best_model.model_name
        best_metrics = self.results[best_model_name]['test_metrics']
        
        ax4.text(0.1, 0.8, f"Best Model: {best_model_name}", fontsize=16, fontweight='bold')
        ax4.text(0.1, 0.6, f"R2 Score: {best_metrics['r2_score']:.4f}", fontsize=12)
        ax4.text(0.1, 0.5, f"RMSE: {best_metrics['rmse']:.4f}", fontsize=12)
        ax4.text(0.1, 0.4, f"MAE: {best_metrics['mae']:.4f}", fontsize=12)
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
        ax4.set_title('Best Model Summary')
        
        plt.tight_layout()
        
        # Save plot
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Model comparison plot saved to {save_path}")
    
    def get_comparison_summary(self) -> pd.DataFrame:
        """Get summary of model comparison results."""
        if not self.results:
            raise ValueError("No models have been compared yet")
        
        summary_data = []
        for name, result in self.results.items():
            test_metrics = result['test_metrics']
            summary_data.append({
                'Model': name,
                'R2_Score': test_metrics['r2_score'],
                'RMSE': test_metrics['rmse'],
                'MAE': test_metrics['mae'],
                'MSE': test_metrics['mse']
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('R2_Score', ascending=False)
        
        return summary_df

def create_default_models() -> List[BaseModel]:
    """Create default set of models for comparison."""
    return [
        LinearRegressionModel(),
        RandomForestModel(n_estimators=100),
        GradientBoostingModel(n_estimators=100, learning_rate=0.1)
    ]
