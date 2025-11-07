import pandas as pd 
from src.feature.preprocessing import preprocess_data
from src.feature.feature_engineering import create_features
from src.model.training import train_model
from src.model.evaluation import evaluate_model

def main():
    # Load dataset
    df = pd.read_csv("data/Ghana_Housing_Rentals.csv")
    
    # Clean and process
    df = preprocess_data(df)
    df = create_features(df)
    
    # Train model
    model, X_test, y_test = train_model(df, target_column="price")
    
    # Evaluate
    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()
