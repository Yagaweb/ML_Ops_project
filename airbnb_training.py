from contextlib import closing
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from catboost import CatBoostRegressor
from dotenv import dotenv_values
import pandas as pd


CSV_DTYPES = {'listing_id': 'string'}
NUMERIC_FEATURES = [
    'latitude',
    'longitude',
    'accommodates',
    'bathrooms',
    'bedrooms',
    'beds',
    'minimum_nights',
]
CATEGORICAL_FEATURES = ['neighbourhood_cleansed', 'property_type', 'room_type']


def read_s3_csv(s3, bucket, key):
    response = s3.get_object(Bucket=bucket, Key=key)
    with closing(response['Body']) as body:
        return pd.read_csv(body, dtype=CSV_DTYPES)


def read_data(bucket, key, local_path=None):
    try:
        with closing(boto3.client('s3', endpoint_url=os.getenv('AWS_ENDPOINT_URL_S3'))) as s3:
            return read_s3_csv(s3, bucket, key)
    except (BotoCoreError, ClientError, OSError):
        if not local_path:
            raise
        print('Переходим к локальной копии после ошибки чтения из S3.')
        return pd.read_csv(local_path, dtype=CSV_DTYPES)


def read_listings(project_dir: Path) -> pd.DataFrame:
    file_settings = dotenv_values(project_dir / '.env')
    aws_variables = (
        'AWS_ACCESS_KEY_ID',
        'AWS_SECRET_ACCESS_KEY',
        'AWS_SESSION_TOKEN',
        'AWS_DEFAULT_REGION',
        'AWS_ENDPOINT_URL_S3',
    )
    for name in aws_variables:
        if value := file_settings.get(name):
            os.environ.setdefault(name, value)

    address_variables = ('S3_DATA_URI', 'S3_BUCKET', 'S3_KEY')
    has_env_address = any(os.getenv(name) for name in address_variables)
    address_settings = os.environ if has_env_address else file_settings
    bucket, key = address_settings.get('S3_BUCKET'), address_settings.get('S3_KEY')
    if uri := address_settings.get('S3_DATA_URI'):
        if bucket or key:
            raise ValueError('Укажите либо S3_DATA_URI, либо S3_BUCKET и S3_KEY.')
        address = urlsplit(uri)
        if address.scheme != 's3' or address.query or address.fragment:
            raise ValueError('S3_DATA_URI должен иметь формат s3://bucket/key.')
        bucket, key = address.netloc, unquote(address.path.removeprefix('/'))

    if not bucket or not key:
        raise ValueError('Укажите S3_DATA_URI или пару S3_BUCKET и S3_KEY в .env или окружении ядра.')

    local_path = os.getenv('S3_LOCAL_PATH', file_settings.get('S3_LOCAL_PATH'))
    return read_data(bucket, key, local_path=local_path)


def split_snapshots(snapshot_dates: pd.Series, duplicate_rows: pd.Series) -> dict[str, pd.Series]:
    months = snapshot_dates.dt.to_period('M')
    split_months = {'train': '2026-03', 'validation': '2026-06', 'test': '2026-09'}
    masks = {
        name: months.eq(pd.Period(month, freq='M')) & ~duplicate_rows
        for name, month in split_months.items()
    }
    if not all(mask.any() for mask in masks.values()):
        raise ValueError('Нужны снимки за март, июнь и сентябрь 2026 года.')
    if not (
        snapshot_dates[masks['train']].max() < snapshot_dates[masks['validation']].min()
        and snapshot_dates[masks['validation']].max() < snapshot_dates[masks['test']].min()
    ):
        raise ValueError('Даты train, validation и test должны идти последовательно.')
    return masks


def make_regressor() -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function='MAE',
        eval_metric='MAE',
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        cat_features=CATEGORICAL_FEATURES,
        random_seed=42,
        allow_writing_files=False,
        verbose=False,
    )
