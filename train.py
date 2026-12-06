import argparse
from pathlib import Path

from sklearn.metrics import mean_absolute_error

from airbnb_training import fit_pipeline, read_listings, save_pipeline, split_training_data


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description='Обучение CatBoost на снимках Inside Airbnb.')
    parser.add_argument(
        '--model-path',
        type=Path,
        default=project_dir / 'artifacts' / 'model.pkl',
        help='Путь к файлу обученного пайплайна.',
    )
    args = parser.parse_args()

    listings = read_listings(project_dir)
    print(f'Загружено строк — {len(listings)}. Столбцов — {listings.shape[1]}.')
    splits = split_training_data(listings)
    for name, (features, _) in splits.items():
        print(f'{name} — {len(features)} строк.')

    pipeline = fit_pipeline(*splits['train'], *splits['validation'])
    print(f"Деревьев в обученном CatBoost — {pipeline.named_steps['model'].tree_count_}.")

    for name in ('validation', 'test'):
        features, target = splits[name]
        score = mean_absolute_error(target, pipeline.predict(features))
        print(f'MAE {name} = {score:.3f}')

    save_pipeline(pipeline, args.model_path)
    print(f'Пайплайн сохранён в {args.model_path}.')


if __name__ == '__main__':
    main()
