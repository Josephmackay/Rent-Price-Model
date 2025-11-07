import pytest
import pandas as pd
from src.feature.preprocessing import preprocess_data


@pytest.fixture
def sample_df():
    """Fixture that provides a small sample dataset for preprocessing tests."""
    data = {
        "url": ["abc.com", "def.com"],
        "region": ["Greater Accra", "Ashanti"],
        "location": ["Accra", "Kumasi"],
        "category": ["apartment", "house"],
        "condition": ["newly built", "used"],
        "is_furnished": ["yes", "no"],
        "locality": ["East Legon", "Airport"],
        "parking_space": [1, 2],
        "listing_type": ["rent", "sale"],
        "name": ["nice house", "villa"],
        "amenities": ["AC, TV, Water", "TV, Internet, Security"]
    }
    return pd.DataFrame(data)


def test_preprocess_returns_dataframe(sample_df):
    """Test that preprocess_data returns a DataFrame."""
    df_clean = preprocess_data(sample_df)
    assert isinstance(df_clean, pd.DataFrame)


def test_columns_removed(sample_df):
    """Test that unwanted columns are dropped."""
    df_clean = preprocess_data(sample_df)
    for col in ["url", "region", "location", "listing_type", "name", "amenities"]:
        assert col not in df_clean.columns


def test_amenities_encoded(sample_df):
    """Test that amenities are properly encoded."""
    df_clean = preprocess_data(sample_df)
    # Expect at least one amenity column to appear
    amenities_columns = {"AC", "TV", "Water", "Internet", "Security"}
    assert any(col in df_clean.columns for col in amenities_columns)


