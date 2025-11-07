from sklearn.model_selection import GridSearchCV
import xgboost as xgb
from src.logs.logger_conf import get_logger
logger = get_logger(__name__)

def tune_xgboost(X_train, y_train):
    """
    Performs hyperparameter tuning for XGBoost using GridSearchCV.
    """
    xgb_model = xgb.XGBRegressor(objective="reg:squarederror", random_state=42)
    
    # Define parameter grid
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1, 0.2],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0]
    }
    
    # Grid search
    grid_search = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        cv=3,
        scoring="neg_root_mean_squared_error",
        verbose=2,
        n_jobs=-1
    )
    
    grid_search.fit(X_train, y_train)
    
    logger.info(f" Best Parameters: {grid_search.best_params_}")
    logger.info(f" Best RMSE: {-grid_search.best_score_:.3f}")
    
    return grid_search.best_estimator_
