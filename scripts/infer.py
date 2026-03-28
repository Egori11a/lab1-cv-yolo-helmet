"""Инференс YOLOv11 на изображении или каталоге изображений."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    """Разбор параметров инференса."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Путь к весам .pt")
    parser.add_argument(
        "--source",
        default="data/helmet_yolo/images/test",
        help="Путь к изображению, каталогу изображений или URL",
    )
    parser.add_argument("--project", default="runs/predict", help="Каталог сохранения предсказаний")
    parser.add_argument("--name", default="helmet_demo", help="Имя запуска инференса")
    parser.add_argument("--device", default="cpu", help="Устройство инференса")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности")
    return parser.parse_args()


def main() -> None:
    """Точка входа инференса и сохранения изображений с детекциями."""
    args = parse_args()
    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"Файл весов не найден: {weights_path}")

    model = YOLO(str(weights_path))
    resolved_project = str(Path(args.project).resolve())
    predictions = model.predict(
        source=args.source,
        project=resolved_project,
        name=args.name,
        conf=args.conf,
        device=args.device,
        save=True,
    )

    result_dir = Path(resolved_project) / args.name
    if predictions and getattr(predictions[0], "save_dir", None):
        result_dir = Path(predictions[0].save_dir)

    print(f"Результаты инференса сохранены: {result_dir}")


if __name__ == "__main__":
    main()
