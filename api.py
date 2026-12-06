from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
from pathlib import Path
import pickle

from fastapi import FastAPI, Request
import pandas as pd
from pydantic import BaseModel, ConfigDict
from sklearn.pipeline import Pipeline


class ListingFeatures(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str | None = None
    property_type: str | None = None
    room_type: str | None = None


class PricePrediction(BaseModel):
    prediction: float


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    default_path = Path(__file__).resolve().parent / 'artifacts' / 'model.pkl'
    model_path = Path(os.getenv('MODEL_PATH') or default_path)
    with model_path.open('rb') as file:
        pipeline = pickle.load(file)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f'Файл {model_path} должен содержать обученный sklearn.Pipeline.')
    app.state.pipeline = pipeline
    yield


app = FastAPI(title='Прогноз цены объявления', lifespan=lifespan)


@app.post('/predict')
def predict(features: ListingFeatures, request: Request) -> PricePrediction:
    """Вернуть прогноз цены одного объявления в единицах исходного набора данных."""
    listing = pd.DataFrame([features.model_dump()])
    prediction = request.app.state.pipeline.predict(listing)[0]
    return PricePrediction(prediction=float(prediction))
