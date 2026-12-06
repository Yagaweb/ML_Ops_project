# MLOps · ДЗ1

## Задача

Предсказать цену объявления о краткосрочной аренде по его характеристикам. Целевая переменная `price` числовая, поэтому это задача регрессии. Базовый прогноз будет равен медиане цены на обучающей выборке. Качество модели и базового прогноза сравним на отложенной выборке по MAE в единицах исходной цены.

Предобработку числовых и категориальных признаков и модель объединим в `sklearn.Pipeline`. Пайплайн сохраним в `model.pkl` для сервиса предсказаний на FastAPI.

## Данные

Подготовленный CSV хранится в Yandex Object Storage по адресу `s3://mlops26-course-bucket/prepared/listings.csv`. В файле 20 151 строка и 13 столбцов. Данные охватывают 8 986 уникальных объявлений за три даты снимка. Чтение идёт напрямую из S3 через `boto3`.

| Поля | Содержание |
| --- | --- |
| `listing_id`, `snapshot_date` | Идентификатор объявления и дата снимка. Одно объявление может встречаться на нескольких датах. |
| `latitude`, `longitude`, `neighbourhood_cleansed` | Координаты и район объявления. |
| `accommodates`, `bathrooms`, `bedrooms`, `beds` | Вместимость и характеристики жилья. |
| `minimum_nights` | Минимальное число ночей. |
| `property_type`, `room_type` | Тип жилья и тип комнаты. |
| `price` | Цена, целевая переменная. |

`price` заполнена во всех строках. Пропуски есть в `bathrooms`, `bedrooms`, `beds` и `minimum_nights`. Параметры заполнения пропусков будем определять только на обучающей выборке.

## Структура проекта

```text
.
├── notebooks/            # Ноутбуки для обучения и проверки пайплайна
├── requirements.txt      # Зависимости для чтения S3, модели и API
├── requirements-dev.txt  # Основные зависимости и JupyterLab
├── .python-version        # Версия Python для проекта
├── .env.example           # Шаблон переменных окружения
├── .gitignore             # Исключения Git
├── .dockerignore          # Исключения контекста сборки Docker
└── README.md              # Данные, настройка и запуск
```

Рабочее окружение находится в `.venv/`, ключи и адрес датасета хранятся в локальном `.env`. В `notebooks/` появятся `01_training.ipynb` и `02_pipeline.ipynb` по мере реализации ДЗ1.

## Локальное окружение

В корне проекта создайте окружение Python 3.11 и установите пакеты.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
```

## Доступ к S3

При первом запуске создайте локальный `.env` из шаблона. Команда сохраняет существующий файл.

```bash
test -f .env || (umask 077; cp .env.example .env)
```

Заполните `.env` следующими настройками. В `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` подставьте идентификатор и секретную часть статического ключа сервисного аккаунта с правом чтения объекта.

```dotenv
S3_DATA_URI=s3://mlops26-course-bucket/prepared/listings.csv
AWS_ENDPOINT_URL_S3=https://storage.yandexcloud.net
AWS_DEFAULT_REGION=ru-central1
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
```

Если используете временные ключи, задайте также `AWS_SESSION_TOKEN`. Храните ключи в `.env`. Git и Docker исключают этот файл, локальные данные в `data/` и артефакты в `artifacts/`.

## Запуск и проверка

В терминале из корня проекта активируйте окружение и загрузите переменные из `.env`.

```bash
source .venv/bin/activate
set -a
source .env
set +a
```

Проверьте чтение CSV напрямую из S3 в память. Для текущей версии файла команда выведет `(20151, 13)`.

```bash
python - <<'PY'
from contextlib import closing
import os
from urllib.parse import urlsplit

import boto3
import pandas as pd

uri = urlsplit(os.environ['S3_DATA_URI'])
with closing(boto3.client('s3', endpoint_url=os.environ['AWS_ENDPOINT_URL_S3'])) as s3:
    response = s3.get_object(Bucket=uri.netloc, Key=uri.path.removeprefix('/'))
    with closing(response['Body']) as body:
        print(pd.read_csv(body).shape)
PY
```

Запустите JupyterLab в том же терминале и выберите ядро **Python 3 (ipykernel)** в ноутбуке.

```bash
python -m jupyterlab
```

## Docker и Git

Для контейнеров понадобятся Docker Engine и Docker Compose. На macOS запустите Docker Desktop и проверьте окружение.

```bash
docker compose version
docker run --rm hello-world
```

После реализации обучения и API команда `docker compose up --build` запустит `train`, который сохранит `model.pkl` в общий том. После успешного завершения обучения Compose запустит `api` с готовой моделью.

Разрабатывайте части задания в отдельных ветках от актуальной `main`. В GitHub объединяйте их с `main` через Pull Request.
