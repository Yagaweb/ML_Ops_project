import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app


@pytest.fixture
def client(monkeypatch, saved_pipeline):
    monkeypatch.setenv('MODEL_PATH', str(saved_pipeline))
    with TestClient(app) as test_client:
        yield test_client


def test_predict_returns_pipeline_prediction(client, trained_pipeline):
    listing = {
        'latitude': 55.75,
        'longitude': 37.62,
        'accommodates': 2,
        'bathrooms': None,
        'bedrooms': 1,
        'beds': 2,
        'minimum_nights': 2,
        'neighbourhood_cleansed': 'Center',
        'property_type': None,
        'room_type': 'Entire home/apt',
    }
    expected = trained_pipeline.predict(pd.DataFrame([listing]))[0]

    response = client.post('/predict', json=listing)

    assert response.status_code == 200
    assert response.json() == {'prediction': pytest.approx(expected)}


def test_predict_rejects_missing_required_fields(client):
    response = client.post('/predict', json={'latitude': 55.75})

    assert response.status_code == 422
    errors = response.json()['detail']
    assert {tuple(error['loc']) for error in errors} == {
        ('body', 'longitude'), ('body', 'accommodates'),
    }
