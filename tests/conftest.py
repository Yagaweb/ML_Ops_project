import pandas as pd
import pytest

import airbnb_training


@pytest.fixture(scope='session')
def small_listings():
    listings = pd.DataFrame({
        'listing_id': ['0001', '0002', '0003', '0004'],
        'latitude': [55.75, 55.76, 55.77, 55.78],
        'longitude': [37.62, 37.63, 37.64, 37.65],
        'accommodates': [1, 2, 3, 4],
        'bathrooms': [1.0, None, 1.0, 2.0],
        'bedrooms': [None, 1, 2, 3],
        'beds': [1, 2, 2, 4],
        'minimum_nights': [1, 2, 2, 3],
        'neighbourhood_cleansed': ['Center', 'Center', 'West', 'West'],
        'property_type': [None, 'Apartment', 'Apartment', 'House'],
        'room_type': ['Private room', 'Entire home/apt', 'Entire home/apt', 'Entire home/apt'],
        'price': [50, 65, 80, 100],
    })
    snapshots = pd.concat([
        listings.assign(snapshot_date='2026-03-21'),
        listings.assign(snapshot_date='2026-06-19', price=listings['price'] + 100),
        listings.assign(snapshot_date='2026-09-17', price=listings['price'] + 200),
    ], ignore_index=True)
    return pd.concat([snapshots, snapshots.iloc[[0]]], ignore_index=True)


@pytest.fixture(scope='session')
def small_splits(small_listings):
    return airbnb_training.split_training_data(small_listings)


@pytest.fixture(scope='session')
def trained_pipeline(small_splits):
    make_regressor = airbnb_training.make_regressor

    def short_regressor(*, depth):
        return make_regressor(depth=depth).set_params(iterations=5, thread_count=1)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(airbnb_training, 'make_regressor', short_regressor)
        return airbnb_training.fit_pipeline(
            *small_splits['train'], *small_splits['validation'], depth=2,
        )


@pytest.fixture
def saved_pipeline(trained_pipeline, tmp_path):
    path = tmp_path / 'artifacts' / 'model.pkl'
    airbnb_training.save_pipeline(trained_pipeline, path)
    return path
