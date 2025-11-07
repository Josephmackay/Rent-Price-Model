import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from src.logs.logger_conf import get_logger
logger = get_logger(__name__)

def evaluate_model(model, X_test, y_test):
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Compute metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    logger.info(f" Model Evaluation:")
    logger.info(f"  RMSE: {rmse:.3f}")
    logger.info(f"  R²: {r2:.3f}")
    
    return rmse, r2
