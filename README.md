# MLOps · ДЗ1

Учебный проект для чтения данных из S3 через `boto3`, обучения и сохранения `sklearn.Pipeline`, а затем получения предсказаний через FastAPI. Датасет и тип задачи выберем на этапе работы с данными.

## Локальное окружение

В корне проекта создайте окружение Python 3.11 и установите пакеты.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip check
python -m jupyterlab
```

В JupyterLab откройте папку `notebooks/` и выберите ядро **Python 3 (ipykernel)**. Основные зависимости указаны в `requirements.txt`. `requirements-dev.txt` добавляет JupyterLab для локальной разработки.

## Доступ к S3

Когда будет известно расположение данных, скопируйте `.env.example` в `.env` и заполните нужные поля.

| Переменная | Назначение |
| --- | --- |
| `S3_DATA_URI` | Путь к объекту в формате `s3://bucket/key`. |
| `AWS_DEFAULT_REGION` | Регион хранилища. |
| `AWS_ENDPOINT_URL_S3` | URL API S3-совместимого хранилища. Для стандартного AWS S3 оставьте поле незаданным. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | Ключи при авторизации через переменные окружения. При использовании настроенного AWS-профиля оставьте оба поля незаданными. |
| `AWS_SESSION_TOKEN` | Токен для временных ключей. |

Загрузите переменные и запустите JupyterLab из того же терминала.

```bash
source .venv/bin/activate
set -a
source .env
set +a
python -m jupyterlab
```

Храните ключи в локальном `.env` или в стандартной конфигурации AWS. `.env`, локальные данные в `data/` и артефакты в `artifacts/` исключены из Git и контекста сборки Docker.

## Docker и Git

Для контейнеров понадобятся Docker Engine и Docker Compose. На macOS запустите Docker Desktop и проверьте окружение.

```bash
docker compose version
docker run --rm hello-world
```

После реализации обучения и API Docker Compose будет запускать `train`, сохранять `model.pkl` в общий том и запускать `api` после успешного завершения `train`.

Разрабатывайте части задания в отдельных ветках от актуальной `main`. В GitHub объединяйте их с `main` через Pull Request.
