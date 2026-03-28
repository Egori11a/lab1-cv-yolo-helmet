"""Загрузка датасета детекции касок из Kaggle и сохранение пути к источнику."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import kagglehub

DATASET_REF = "shashwatwork/safety-helmet-detection-with-extended-labels"
EXPECTED_DIRNAME = "Safety Helmet Wearing Dataset"


def parse_args() -> argparse.Namespace:
    """Разбор аргументов командной строки для загрузки датасета."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--meta-output",
        default="data/source_path.json",
        help="Путь к JSON-файлу с информацией об источнике датасета",
    )
    return parser.parse_args()


def locate_dataset_dir(download_root: Path) -> Path:
    """Поиск каталога с изображениями и аннотациями после загрузки."""
    candidates = [
        path
        for path in download_root.rglob(EXPECTED_DIRNAME)
        if path.is_dir() and (path / "Images").exists() and (path / "Annotations").exists()
    ]
    if not candidates:
        raise FileNotFoundError(
            f"Каталог '{EXPECTED_DIRNAME}' с подпапками Images/Annotations не найден в {download_root}"
        )
    return candidates[0]


def main() -> None:
    """Точка входа: загрузка датасета и запись метаданных для последующих шагов."""
    args = parse_args()

    download_path = Path(kagglehub.dataset_download(DATASET_REF)).resolve()
    dataset_dir = locate_dataset_dir(download_path)

    output_path = Path(args.meta_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_ref": DATASET_REF,
        "download_root": str(download_path),
        "dataset_dir": str(dataset_dir),
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Загрузка выполнена. Каталог датасета: {dataset_dir}")
    print(f"Метаданные сохранены: {output_path}")


if __name__ == "__main__":
    main()
