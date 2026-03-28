"""Обучение и валидация baseline/improved конфигураций YOLOv11."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

from ultralytics import YOLO

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "baseline": {
        "model": "yolo11n.pt",
        "epochs": 2,
        "imgsz": 640,
        "batch": 16,
        "patience": 10,
        "optimizer": "auto",
    },
    "improved": {
        "model": "yolo11s.pt",
        "epochs": 3,
        "imgsz": 640,
        "batch": 16,
        "patience": 15,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": True,
        "mosaic": 1.0,
        "mixup": 0.2,
    },
}


def parse_args() -> argparse.Namespace:
    """Разбор параметров запуска экспериментов."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/helmet_yolo/data.yaml", help="Путь к data.yaml")
    parser.add_argument("--project", default="runs/detect", help="Каталог сохранения результатов")
    parser.add_argument("--device", default="cpu", help="Устройство обучения, например cpu или 0")
    parser.add_argument(
        "--only",
        choices=["baseline", "improved", "all"],
        default="all",
        help="Выбор набора экспериментов",
    )
    parser.add_argument("--fast", action="store_true", help="Сокращённый режим для проверки пайплайна")
    parser.add_argument("--output", default="reports/metrics.json", help="Путь к JSON с метриками")
    return parser.parse_args()


def build_experiments(fast_mode: bool) -> dict[str, dict[str, Any]]:
    """Формирование конфигураций экспериментов, включая быстрый режим."""
    experiments = copy.deepcopy(EXPERIMENTS)
    if fast_mode:
        experiments["baseline"]["epochs"] = 1
        experiments["baseline"]["imgsz"] = 416
        experiments["baseline"]["batch"] = 8

        experiments["improved"]["epochs"] = 2
        experiments["improved"]["imgsz"] = 416
        experiments["improved"]["batch"] = 8
    return experiments


def extract_metrics(metrics: Any) -> dict[str, float]:
    """Извлечение целевых метрик из результатов Ultralytics."""
    results_dict = getattr(metrics, "results_dict", {}) or {}

    def get_value(metric_name: str) -> float:
        value = results_dict.get(metric_name, 0.0)
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    return {
        "precision": get_value("metrics/precision(B)"),
        "recall": get_value("metrics/recall(B)"),
        "mAP50": get_value("metrics/mAP50(B)"),
        "mAP50-95": get_value("metrics/mAP50-95(B)"),
    }


def train_and_validate(
    experiment_name: str,
    config: dict[str, Any],
    data: str,
    project: str,
    device: str,
) -> dict[str, Any]:
    """Выполнение одного эксперимента: обучение и отдельная валидация лучшего веса."""
    resolved_project = str(Path(project).resolve())
    model = YOLO(config["model"])

    train_args = {
        "data": data,
        "epochs": config["epochs"],
        "imgsz": config["imgsz"],
        "batch": config["batch"],
        "project": resolved_project,
        "name": experiment_name,
        "device": device,
        "patience": config.get("patience", 10),
        "optimizer": config.get("optimizer", "auto"),
        "cos_lr": config.get("cos_lr", False),
        "mosaic": config.get("mosaic", 1.0),
        "mixup": config.get("mixup", 0.0),
    }

    for optional_key in ("lr0", "lrf"):
        if optional_key in config:
            train_args[optional_key] = config[optional_key]

    started = time.perf_counter()
    model.train(**train_args)
    train_seconds = round(time.perf_counter() - started, 2)

    project_dir = Path(resolved_project)
    candidates = sorted(
        project_dir.glob(f"{experiment_name}*/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"Лучший вес не найден для эксперимента '{experiment_name}'")
    best_weights = candidates[0]

    val_metrics = YOLO(str(best_weights)).val(
        data=data,
        imgsz=config["imgsz"],
        batch=config["batch"],
        device=device,
        project=resolved_project,
        name=f"{experiment_name}_val",
    )

    return {
        "experiment": experiment_name,
        "model": config["model"],
        "epochs": config["epochs"],
        "imgsz": config["imgsz"],
        "batch": config["batch"],
        "weights": str(best_weights.resolve()),
        "train_seconds": train_seconds,
        "metrics": extract_metrics(val_metrics),
    }


def save_metrics(metrics: list[dict[str, Any]], output_path: Path) -> None:
    """Сохранение списка метрик в JSON-файл."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Точка входа запуска baseline/improved экспериментов."""
    args = parse_args()
    experiments = build_experiments(args.fast)
    selected = list(experiments.keys()) if args.only == "all" else [args.only]

    results: list[dict[str, Any]] = []
    for experiment_name in selected:
        result = train_and_validate(
            experiment_name=experiment_name,
            config=experiments[experiment_name],
            data=args.data,
            project=args.project,
            device=args.device,
        )
        results.append(result)

    save_metrics(results, Path(args.output))
    print(f"Метрики сохранены в {args.output}")


if __name__ == "__main__":
    main()
