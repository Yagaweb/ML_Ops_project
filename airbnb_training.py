from contextlib import closing
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from catboost import CatBoostRegressor
from dotenv import dotenv_values
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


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


def split_training_data(listings: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    snapshot_dates = pd.to_datetime(listings['snapshot_date'], format='%Y-%m-%d')
    target = listings['price']
    if snapshot_dates.isna().any():
        raise ValueError('Каждой строке нужна дата снимка.')
    if not pd.api.types.is_numeric_dtype(target) or target.isna().any():
        raise ValueError('Столбец price должен содержать числовые значения без пропусков.')

    features = listings[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    masks = split_snapshots(snapshot_dates, listings.duplicated())
    return {name: (features.loc[mask], target.loc[mask]) for name, mask in masks.items()}


def make_regressor(*, depth: int = 6) -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function='MAE',
        eval_metric='MAE',
        iterations=1000,
        learning_rate=0.05,
        depth=depth,
        cat_features=CATEGORICAL_FEATURES,
        random_seed=42,
        allow_writing_files=False,
        verbose=False,
    )


def fit_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    *,
    depth: int = 6,
) -> Pipeline:
    categorical_imputer = SimpleImputer(
        missing_values=pd.NA,
        strategy='constant',
        fill_value='__missing__',
        keep_empty_features=True,
    )
    preprocessing = ColumnTransformer(
        [
            ('numeric', 'passthrough', NUMERIC_FEATURES),
            ('categorical', categorical_imputer, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform='pandas')
    pipeline = Pipeline([
        ('preprocess', preprocessing),
        ('model', make_regressor(depth=depth)),
    ])

    # CatBoost receives eval_set directly, so apply the train-fitted transformation here.
    validation_preprocessing = clone(preprocessing).fit(X_train)
    validation_features = validation_preprocessing.transform(X_validation)
    return pipeline.fit(
        X_train,
        y_train,
        model__eval_set=(validation_features, y_validation),
        model__use_best_model=True,
        model__early_stopping_rounds=75,
    )


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary_dir:
        temporary_model = Path(temporary_dir) / path.name
        with temporary_model.open('wb') as file:
            pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_model.replace(path)
