import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans and encodes the Ghana housing rental dataset.
    Steps include:
    - Dropping unnecessary columns
    - Filtering region
    - Encoding categorical variables
    - Cleaning amenities list
    """
    
    # Drop irrelevant columns
    df = df.drop(["url"], axis=1)
    
    # Filter region
    df = df[df["region"] == "Greater Accra"]
    df = df.drop(["region"], axis=1)
    
    # Drop unneeded location column
    df = df.drop(["location"], axis=1)
    
    # One-hot encode selected categorical columns
    df = pd.get_dummies(df, columns=["category", "condition", "is_furnished", "locality"], dtype=int)
    
    # Convert parking_space to integer
    df["parking_space"] = df["parking_space"].astype(int)
    
    # Drop listing_type and name
    df = df.drop(["listing_type", "name"], axis=1)
    
    # Process amenities
    df["amenities_list"] = df["amenities"].str.split(",").apply(lambda x: [a.strip() for a in x])
    
    # MultiLabel encode amenities
    mlb = MultiLabelBinarizer()
    amenities_encoded = mlb.fit_transform(df["amenities_list"])
    encoded_df = pd.DataFrame(amenities_encoded, columns=mlb.classes_, index=df.index)
    
    # Merge encoded amenities
    df = pd.concat([df, encoded_df], axis=1)
    
    # Drop old columns
    df.drop(columns=["amenities", "amenities_list"], inplace=True)
    
    return df

