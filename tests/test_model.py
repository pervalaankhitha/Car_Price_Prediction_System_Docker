from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import FEATURE_COLS

MODEL_PATH = Path("models/final_car_price_model.pkl")


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


def test_model_pipeline_structure(model):
    """Ensure the champion is a Pipeline with preprocessor and model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "preprocessor" in step_names, "Pipeline missing 'preprocessor' stage"
    assert "model" in step_names, "Pipeline missing 'model' stage"


def test_single_row_inference(model):
    """Test inference on typical vehicle specifications."""
    sample = pd.DataFrame([{
        "Year": 2011,
        "Engine HP": 335,
        "Engine Cylinders": 6,
        "Number of Doors": 2,
        "highway MPG": 26.0,
        "city mpg": 19.0,
        "Popularity": 3916,
        "Make": "BMW",
        "Model": "1 Series M",
        "Engine Fuel Type": "premium unleaded (required)",
        "Transmission Type": "MANUAL",
        "Driven_Wheels": "rear wheel drive",
        "Vehicle Style": "Coupe",
        "Market Category": "Factory Tuner,Luxury,High-Performance",
        "Vehicle Size": "Compact",
    }])[FEATURE_COLS]

    pred = model.predict(sample)
    assert len(pred) == 1
    assert np.isfinite(pred[0])
    assert pred[0] > 0


def test_batch_inference(model):
    """Test batch inference across multiple distinct vehicles."""
    batch = pd.DataFrame([
        {
            "Year": 2011, "Engine HP": 335, "Engine Cylinders": 6, "Number of Doors": 2,
            "highway MPG": 26.0, "city mpg": 19.0, "Popularity": 3916,
            "Make": "BMW", "Model": "1 Series M", "Engine Fuel Type": "premium unleaded (required)",
            "Transmission Type": "MANUAL", "Driven_Wheels": "rear wheel drive",
            "Vehicle Style": "Coupe", "Market Category": "Factory Tuner,Luxury,High-Performance",
            "Vehicle Size": "Compact",
        },
        {
            "Year": 2016, "Engine HP": 180, "Engine Cylinders": 4, "Number of Doors": 4,
            "highway MPG": 34.0, "city mpg": 25.0, "Popularity": 2009,
            "Make": "Audi", "Model": "A3", "Engine Fuel Type": "premium unleaded (recommended)",
            "Transmission Type": "AUTOMATED_MANUAL", "Driven_Wheels": "front wheel drive",
            "Vehicle Style": "Sedan", "Market Category": "Luxury",
            "Vehicle Size": "Compact",
        },
        {
            "Year": 2017, "Engine HP": 292, "Engine Cylinders": 6, "Number of Doors": 4,
            "highway MPG": 30.0, "city mpg": 19.0, "Popularity": 1013,
            "Make": "Chrysler", "Model": "300", "Engine Fuel Type": "regular unleaded",
            "Transmission Type": "AUTOMATIC", "Driven_Wheels": "rear wheel drive",
            "Vehicle Style": "Sedan", "Market Category": "Performance",
            "Vehicle Size": "Large",
        },
    ])[FEATURE_COLS]

    preds = model.predict(batch)
    assert len(preds) == 3
    assert np.all(np.isfinite(preds))
    assert np.all(preds > 0)


def test_prediction_determinism(model):
    """Ensure identical inputs yield identical MSRP predictions."""
    sample = pd.DataFrame([{
        "Year": 2015,
        "Engine HP": 240,
        "Engine Cylinders": 4,
        "Number of Doors": 4,
        "highway MPG": 30.0,
        "city mpg": 22.0,
        "Popularity": 1500,
        "Make": "BMW",
        "Model": "3 Series",
        "Engine Fuel Type": "premium unleaded (required)",
        "Transmission Type": "AUTOMATIC",
        "Driven_Wheels": "all wheel drive",
        "Vehicle Style": "Sedan",
        "Market Category": "Luxury",
        "Vehicle Size": "Midsize",
    }])[FEATURE_COLS]

    pred_1 = model.predict(sample)[0]
    pred_2 = model.predict(sample)[0]
    assert np.isclose(pred_1, pred_2)
