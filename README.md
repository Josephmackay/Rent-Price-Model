🏠 Rent Price Prediction Model

This project predicts rental prices of houses in Ghana using an end-to-end Machine Learning pipeline built with Python and XGBoost.
It automates data preprocessing, feature engineering, model training, evaluation, and hyperparameter tuning.

⚙️ Installation & Setup
1️⃣ Clone or copy the project folder
git clone https://github.com/yourusername/rent-price-model.git
cd "Rent Price Model"

2️⃣ Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate     # For Windows
# or
source .venv/bin/activate    # For macOS/Linux

3️⃣ Install all dependencies
pip install -r requirements.txt

🚀 Running the Model Pipeline

To execute the entire workflow (load → preprocess → feature engineer → train → evaluate):

python -m src.main


This will:

Load the dataset (data/Ghana_Housing_Rentals.csv)

Clean and preprocess the data

Perform feature engineering

Train an XGBoost Regressor

Evaluate the model on test data

Save the trained model at:

models/xgboost_model.pkl


Log all steps in:

logs/pipeline.log

📈 Model Details

Algorithm Used: XGBoost Regressor
Target Variable: price
Metrics Evaluated:

RMSE (Root Mean Square Error)

R² Score (Coefficient of Determination)

🧠 How to Use the Trained Model

To use the saved model for predictions:

import joblib
import pandas as pd

# Load model
model = joblib.load("models/xgboost_model.pkl")

# Prepare new data (must match training features)
new_data = pd.DataFrame({
    "bedrooms": [3],
    "bathrooms": [2],
    "region": ["Greater Accra"],
    "furnished": [furnished"],

})

# Make prediction
predicted_price = model.predict(new_data)
print(f"Predicted Rent Price: GHS {predicted_price[0]:.2f}")

🧾 Logging

All training and evaluation logs are automatically saved in:

logs/pipeline.log


Each log includes timestamps, process names, and success/error messages for easier debugging.

✨ Future Improvements

Add web-based interface for predictions (e.g., Streamlit or Flask)

Include advanced feature selection

Add model comparison dashboard

👨‍💻 Author

Joseph Adibo
📍 Ghana
🚀 Passionate about Machine Learning & Education Innovation