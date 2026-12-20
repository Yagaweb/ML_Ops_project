# MLOps · прогноз цены краткосрочной аренды

Проект ДЗ1 по MLOps на данных Inside Airbnb. `train` читает CSV из Yandex Object Storage, обучает `CatBoostRegressor` в составе `sklearn.Pipeline` и сохраняет `model.pkl` в Docker-том. После успешного завершения `train` сервис `api` загружает пайплайн из того же тома и предсказывает `price` по характеристикам жилья.

## Запуск через Docker

### Настройка S3

Установите Docker Engine с Docker Compose и выполните из корня репозитория команду создания локального `.env`.

```bash
test -f .env || (umask 077; cp .env.example .env)
```

В `.env` укажите идентификатор и секретную часть ключа сервисного аккаунта с правом чтения объекта.

```dotenv
S3_DATA_URI=s3://mlops26-course-bucket/prepared/listings.csv
AWS_ENDPOINT_URL_S3=https://storage.yandexcloud.net
AWS_DEFAULT_REGION=ru-central1
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
```

Для временных ключей добавьте `AWS_SESSION_TOKEN`. Для подключения через `S3_BUCKET` и `S3_KEY` оставьте `S3_DATA_URI` пустой. Compose передаёт ключи сервису `train` при запуске. `.env` исключён из Git и контекста сборки Docker.

### Проверка полного запуска

```bash
docker compose config --quiet
docker compose up --build --force-recreate --wait
docker compose ps -a
docker compose logs train
```

`train` завершится со статусом `Exited (0)` и сохранит `/artifacts/model.pkl` в именованный том `model_artifacts`. `api` подключит том только для чтения и перейдёт в `Up (healthy)`. `--force-recreate` позволяет повторить проверку с новым запуском обучения.

Отправьте `POST /predict` с синтетическим объявлением.

```bash
curl -fsS http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "latitude": 55.75,
  "longitude": 37.62,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Example district",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
JSON
```

Для текущего снимка пример возвращает `{"prediction":111.95247904367658}`. Поля `latitude`, `longitude` и `accommodates` обязательны. Остальные можно опустить или передать как `null`. Схема запроса доступна в Swagger UI по адресу `http://127.0.0.1:8000/docs`. Для другого локального порта задайте `API_PORT` и подставьте его в URL.

После проверки команда `docker compose down` остановит сервисы и сохранит том с моделью.

## Данные и качество модели

Исходный CSV содержит 20 151 строку, 13 столбцов и 8 986 уникальных объявлений. Перед разбиением удалены 960 полных дублей. Числовые признаки описывают координаты, вместимость, количество ванных, спален и кроватей и минимальный срок аренды. Категориальные признаки — район, тип жилья и тип комнаты. `listing_id` используется для анализа повторов, `snapshot_date` — для временного разбиения, `price` — для обучения и оценки. Числовые пропуски обрабатывает CatBoost, а `ColumnTransformer` заполняет категориальные пропуски фиксированным маркером.

| Выборка | Дата снимка | Строки после удаления дублей | MAE CatBoost | MAE медианы train |
| --- | --- | ---: | ---: | ---: |
| Train | 21 марта 2026 | 5 724 | — | — |
| Validation | 19 июня 2026 | 6 846 | 93,032 | 158,700 |
| Test | 17 сентября 2026 | 6 621 | 84,634 | 145,460 |

MAE приведена в единицах исходной цены. Предобработка настраивается на train, а validation используется для выбора числа деревьев. Test используется для итоговой оценки. Снимки могут содержать одни и те же объявления, поэтому тестовая метрика охватывает как новые, так и повторно встречающиеся объявления.

## Структура проекта

| Файл или каталог | Назначение |
| --- | --- |
| `airbnb_training.py` | Чтение CSV из S3, временное разбиение, обучение и сохранение пайплайна. |
| `train.py` | Одноразовый запуск обучения и расчёта метрик. |
| `api.py` | Загрузка модели при старте FastAPI и обработка `POST /predict`. |
| `inference_dashboard.py` | Локальный анализ CSV с предсказаниями в Streamlit. |
| `Dockerfile.train`, `Dockerfile.api`, `compose.yaml` | Образы сервисов и единый запуск с общим томом. |
| `requirements.txt`, `requirements-dev.txt` | Зависимости сервисов, ноутбуков, тестов и Streamlit. |
| `notebooks/01_training.ipynb` | Анализ данных, обучение CatBoost и оценка на отложенных снимках. |
| `notebooks/02_pipeline.ipynb` | Обучение `Pipeline`, сохранение через `pickle` и проверка совпадения прогнозов после загрузки. |
| `notebooks/03_mlflow.ipynb` | Два эксперимента CatBoost с учётом параметров, метрик и моделей в MLflow. |
| `.env.example` | Шаблон настроек S3. |

## Локальная работа

Из корня репозитория создайте окружение Python 3.11, установите зависимости и запустите JupyterLab. Скрипты, тесты, ноутбуки и Streamlit используют одну `.venv` в корне. `requirements-dev.txt` включает `requirements.txt` и добавляет зависимости для Jupyter, MLflow, тестов и Streamlit.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pip check
.venv/bin/python -m jupyterlab
```

Откройте [01_training.ipynb](notebooks/01_training.ipynb) или [02_pipeline.ipynb](notebooks/02_pipeline.ipynb), выберите ядро Python из `.venv` и выполните **Restart Kernel and Run All Cells**. Ноутбуки читают настройки из `.env` и запускаются независимо. `02_pipeline.ipynb` создаёт локальный `artifacts/model.pkl`.

Для записи экспериментов выполните все ячейки в [03_mlflow.ipynb](notebooks/03_mlflow.ipynb). SQLite и артефакты запусков хранятся в `artifacts/mlflow/`. В последней ячейке `mlflow.search_runs()` показывает два запуска текущего прогона, отсортированные по MAE на валидации.

Тот же batch-скрипт можно запустить локально или отдельно в Docker.

```bash
# В локальном Python
.venv/bin/python train.py --model-path artifacts/model.pkl

# Только сервис обучения в Docker
docker compose up --build --exit-code-from train train
```

Для локального запуска можно задать `S3_LOCAL_PATH` с абсолютным путём к копии того же CSV. При ошибке чтения из S3 скрипт или ноутбук используют эту копию. Каталоги `data/` и `artifacts/` исключены из Git и сборки образов.

## Анализ предсказаний в Streamlit

Из корня проекта установите зависимости и запустите приложение.

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m streamlit run inference_dashboard.py --server.address 127.0.0.1
```

Откройте [localhost:8501](http://127.0.0.1:8501). При первом запуске показан пример на синтетических данных. Загрузите один CSV для анализа или два для сравнения базовой и новой выборок. Файл должен быть в UTF-8 с заголовком и числовыми предсказаниями. Приложение автоматически выбирает столбец `prediction`, а столбец с другим названием можно выбрать вручную. Минимальный пример CSV выглядит так.

```csv
prediction
105.20
137.50
92.80
```

Гистограмма показывает долю объектов в одинаковых ценовых интервалах. Накопленная кривая показывает долю объектов с предсказанием не выше выбранного значения. Сводка содержит число строк, среднее, медиану, разброс и процентили. Пустые и нечисловые значения исключаются из графиков и статистик с указанием числа пропусков. При выборе столбца с фактической ценой приложение считает MAE и RMSE по строкам с обоими значениями. Для работы достаточно CSV-файлов, API можно оставить выключенным.

## Тесты

Установите `requirements-dev.txt` и запустите из корня проекта в окружении `.venv`.

```bash
source .venv/bin/activate
pytest
```

Тесты из `tests/` подменяют S3-клиент, обучают CatBoost за пять итераций на небольшом наборе и проверяют `/predict` через FastAPI `TestClient`. Для API-тестов модель сохраняется во временный файл.

## Git

Части задания разрабатываются в отдельных ветках и попадают в `main` через Pull Request.
