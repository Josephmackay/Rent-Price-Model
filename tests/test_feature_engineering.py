import pytest
import pandas as pd
from src.feature.feature_engineering import create_features


@pytest.fixture
def sample_geo_df():
    """Fixture for testing create_features with coordinates."""
    data = {
        "lat": [5.60, 5.65],
        "lng": [-0.17, -0.20],
    }
    return pd.DataFrame(data)


def test_feature_engineering_output(sample_geo_df):
    """Test that create_features adds expected distance columns."""
    df_feat = create_features(sample_geo_df)
    expected_cols = [
        "accra_mall_dist_km",
        "kotoka_airport_dist_km",
        "circle_dist_km",
        "ug_legon_dist_km",
        "labadi_beach_dist_km"
    ]
    for col in expected_cols:
        assert col in df_feat.columns


def test_distance_values_positive(sample_geo_df):
    """Test that all computed distances are non-negative."""
    df_feat = create_features(sample_geo_df)
    for col in df_feat.columns:
        if col.endswith("_dist_km"):
            assert (df_feat[col] >= 0).all()
