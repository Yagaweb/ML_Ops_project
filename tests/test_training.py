from io import BytesIO
import pickle
from unittest.mock import Mock

import numpy as np
import pandas as pd

import airbnb_training


def test_read_and_split_listings(monkeypatch, tmp_path, small_listings):
    (tmp_path / '.env').write_text(
        'S3_DATA_URI=s3://example-bucket/prepared/test%20listings.csv\n', encoding='utf-8',
    )
    for name in ('S3_DATA_URI', 'S3_BUCKET', 'S3_KEY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('AWS_ENDPOINT_URL_S3', 'https://s3.example.test')

    body = BytesIO(small_listings.to_csv(index=False).encode('utf-8'))
    client = Mock()
    client.get_object.return_value = {'Body': body}
    make_client = Mock(return_value=client)
    monkeypatch.setattr(airbnb_training.boto3, 'client', make_client)

    listings = airbnb_training.read_listings(tmp_path)

    make_client.assert_called_once_with('s3', endpoint_url='https://s3.example.test')
    client.get_object.assert_called_once_with(Bucket='example-bucket', Key='prepared/test listings.csv')
    client.close.assert_called_once_with()
    assert body.closed
    assert isinstance(listings['listing_id'].dtype, pd.StringDtype)
    assert listings['listing_id'].iloc[0] == '0001'
    assert len(listings) == 13

    splits = airbnb_training.split_training_data(listings)

    assert splits.keys() == {'train', 'validation', 'test'}
    feature_names = airbnb_training.NUMERIC_FEATURES + airbnb_training.CATEGORICAL_FEATURES
    for name, prices in (
        ('train', [50, 65, 80, 100]),
        ('validation', [150, 165, 180, 200]),
        ('test', [250, 265, 280, 300]),
    ):
        features, target = splits[name]
        assert features.columns.tolist() == feature_names
        assert len(features) == 4
        assert target.tolist() == prices


def test_pipeline_transforms_features_and_predicts_per_row(trained_pipeline, small_splits):
    features, _ = small_splits['test']
    features = features.copy()
    features.loc[features.index[-1], 'property_type'] = 'Unseen property type'

    transformed = trained_pipeline.named_steps['preprocess'].transform(features)
    predictions = trained_pipeline.predict(features)

    assert transformed.columns.tolist() == features.columns.tolist()
    pd.testing.assert_frame_equal(
        transformed[airbnb_training.NUMERIC_FEATURES],
        features[airbnb_training.NUMERIC_FEATURES],
    )
    assert transformed['property_type'].tolist() == [
        '__missing__', 'Apartment', 'Apartment', 'Unseen property type',
    ]
    assert predictions.shape == (len(features),)
    assert np.isfinite(predictions).all()


def test_pipeline_predictions_match_after_reload(trained_pipeline, small_splits, saved_pipeline):
    features, _ = small_splits['test']
    expected = trained_pipeline.predict(features)

    with saved_pipeline.open('rb') as file:
        restored = pickle.load(file)

    np.testing.assert_array_equal(restored.predict(features), expected)
