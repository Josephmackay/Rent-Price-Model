import xgboost as xgb
from sklearn.model_selection import train_test_split
import joblib
import os
from src.logs.logger_conf import get_logger
logger = get_logger(__name__)

def train_model(df, target_column="price"):
    """
    Trains an XGBoost regression model.
    Splits data into train/test and saves the model as a .pkl file.
    """
    
    # Separate features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize XGBoost model
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    # Train model
    model.fit(X_train, y_train)
    
    # Save model
    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "xgboost_model.pkl")
    joblib.dump(model, model_path)
    
    logger.info("XGBoost model trained and saved successfully!")
    
    return model, X_test, y_test
