from geopy.distance import geodesic

def create_features(df):
    # Define landmarks (example)
    landmarks = {
        "accra_mall": (5.6217, -0.1730),
        "kotoka_airport": (5.6050, -0.1668),
        "circle": (5.5608, -0.2055),
        "ug_legon": (5.6506, -0.1869),
        "labadi_beach": (5.5611, -0.1494),
        }
    
    # Compute distances to each landmark
    for landmark, coords in landmarks.items():
        df[landmark + "_dist_km"] = df.apply(
            lambda row: geodesic((row["lat"], row["lng"]), coords).km, axis=1
        )
    
    return df
