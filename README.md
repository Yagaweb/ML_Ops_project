# MLOps · ДЗ1

## Задача

Предсказать цену объявления о краткосрочной аренде по его характеристикам. Целевая переменная `price` числовая, поэтому это задача регрессии. Обучаем `CatBoostRegressor` на мартовском снимке и выбираем число деревьев по MAE на июньской валидации. Сентябрьский снимок используем для итоговой оценки. Базовый прогноз равен медиане цены в марте.

Предобработка числовых и категориальных признаков и CatBoost объединены в `sklearn.Pipeline`. Ноутбук сохраняет обученный пайплайн через `pickle` для последующего использования в сервисе предсказаний.

## Данные

Подготовленный CSV с данными Inside Airbnb хранится в Yandex Object Storage по адресу `s3://mlops26-course-bucket/prepared/listings.csv`. В файле 20 151 строка и 13 столбцов. Данные охватывают 8 986 уникальных объявлений за три даты снимка. Чтение идёт напрямую из S3 через `boto3`.

| Поля | Содержание |
| --- | --- |
| `listing_id`, `snapshot_date` | Идентификатор объявления и дата снимка. Одно объявление может встречаться на нескольких датах. |
| `latitude`, `longitude`, `neighbourhood_cleansed` | Координаты и район объявления. |
| `accommodates`, `bathrooms`, `bedrooms`, `beds` | Вместимость и характеристики жилья. |
| `minimum_nights` | Минимальное число ночей. |
| `property_type`, `room_type` | Тип жилья и тип комнаты. |
| `price` | Цена, целевая переменная. |

`price` заполнена во всех строках. Числовые пропуски в `bathrooms`, `bedrooms`, `beds` и `minimum_nights` обрабатывает CatBoost. Перед разбиением исключаем 960 полных дублей. Каждая выборка содержит строки своего месяца, в том числе объявления, встречавшиеся в более ранних снимках.

## Структура проекта

```text
.
├── notebooks/            # Ноутбуки для обучения и проверки пайплайна
├── airbnb_training.py      # Чтение S3, разбиение снимков, обучение и сохранение модели
├── train.py                # Одноразовый запуск обучения и оценки
├── Dockerfile.train        # Образ пакетного обучения
├── compose.yaml            # Сервис train и том модели
├── requirements.txt      # Зависимости для чтения S3, модели и API
├── requirements-dev.txt  # Основные зависимости и JupyterLab
├── .python-version        # Версия Python для проекта
├── .env.example           # Шаблон переменных окружения
├── .gitignore             # Исключения Git
├── .dockerignore          # Исключения контекста сборки Docker
└── README.md              # Данные, настройка и запуск
```

Рабочее окружение находится в `.venv/`, ключи и адрес датасета хранятся в локальном `.env`. Ноутбук [01_training.ipynb](notebooks/01_training.ipynb) читает CSV из S3, исследует данные, обучает модель и оценивает её на более поздних снимках.

Ноутбук [02_pipeline.ipynb](notebooks/02_pipeline.ipynb) обучает `Pipeline` с `ColumnTransformer`, сохраняет его в `artifacts/model.pkl` и проверяет совпадение прогнозов после загрузки. Оба ноутбука запускаются независимо в одном окружении.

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

Вместо `S3_DATA_URI` можно задать `S3_BUCKET=mlops26-course-bucket` и `S3_KEY=prepared/listings.csv`. Чтобы включить резервное чтение при ошибке доступа к S3, сети или отсутствующем объекте, положите копию того же CSV в `data/listings.csv` и укажите её абсолютный путь в `S3_LOCAL_PATH`. Ошибки разбора CSV будут видны при выполнении ячейки.

## Запуск и проверка

Запустите JupyterLab из корня проекта через Python из `.venv`.

```bash
.venv/bin/python -m jupyterlab
```

Откройте нужный ноутбук в `notebooks/`, выберите ядро **Python 3 (ipykernel)** из `.venv` и выполните **Restart Kernel and Run All Cells**. В VS Code выберите интерпретатор `.venv/bin/python` в меню выбора ядра. Ноутбук сам читает `.env` из корня проекта. Настройки S3, уже заданные в окружении ядра, имеют приоритет.

## Docker Batch

Запустите Docker Engine и Docker Compose. Из корня проекта соберите образ и выполните одноразовое обучение.

```bash
docker compose up --build --exit-code-from train train
docker compose ps -a train
```

Сервис `train` получает настройки S3 из переменных терминала или локального `.env`, читает CSV напрямую из S3, обучает тот же пайплайн, что и `02_pipeline.ipynb`, и выводит MAE для validation и test. При успешном завершении код выхода равен `0`. Файл `/artifacts/model.pkl` остаётся в именованном томе `model_artifacts`. Последующий сервис `api` будет читать модель из этого тома.

Для запуска того же скрипта в локальном окружении используйте команду из корня проекта.

```bash
.venv/bin/python train.py --model-path artifacts/model.pkl
```

## Git

Разрабатывайте части задания в отдельных ветках от актуальной `main`. В GitHub объединяйте их с `main` через Pull Request.
