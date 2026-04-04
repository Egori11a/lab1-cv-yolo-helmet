"""Полный цикл экспериментов по детекции касок для пунктов 2-4 лабораторной работы."""

from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ultralytics import YOLO

EXPERIMENTS: list[dict[str, Any]] = [
    {
        "id": "s2_baseline_yolo11n",
        "stage": "2_baseline",
        "title": "Бейзлайн YOLO11n",
        "model": "yolo11n.pt",
        "epochs": 3,
        "imgsz": 640,
        "batch": 16,
        "optimizer": "auto",
        "patience": 20,
        "mosaic": 1.0,
        "mixup": 0.0,
    },
    {
        "id": "s2_baseline_yolo11s",
        "stage": "2_baseline",
        "title": "Бейзлайн YOLO11s",
        "model": "yolo11s.pt",
        "epochs": 4,
        "imgsz": 640,
        "batch": 16,
        "optimizer": "auto",
        "patience": 20,
        "mosaic": 1.0,
        "mixup": 0.0,
    },
    {
        "id": "s3_hypothesis_aug",
        "stage": "3_hypothesis",
        "title": "Гипотеза H1: усиление аугментаций",
        "hypothesis": "Усиление mixup и геометрических аугментаций улучшит полноту обнаружения.",
        "model": "yolo11s.pt",
        "epochs": 3,
        "imgsz": 640,
        "batch": 16,
        "optimizer": "auto",
        "patience": 20,
        "mosaic": 1.0,
        "mixup": 0.2,
        "degrees": 5.0,
        "scale": 0.6,
    },
    {
        "id": "s3_hypothesis_opt",
        "stage": "3_hypothesis",
        "title": "Гипотеза H2: оптимизатор AdamW + cosine LR",
        "hypothesis": "AdamW и cosine LR обеспечат более устойчивую сходимость на мелких объектах.",
        "model": "yolo11s.pt",
        "epochs": 3,
        "imgsz": 640,
        "batch": 16,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": True,
        "patience": 20,
        "mosaic": 1.0,
        "mixup": 0.0,
    },
    {
        "id": "s3_improved_combo",
        "stage": "3_improved",
        "title": "Улучшенный бейзлайн (H1 + H2)",
        "model": "yolo11s.pt",
        "epochs": 5,
        "imgsz": 640,
        "batch": 16,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": True,
        "patience": 30,
        "mosaic": 1.0,
        "mixup": 0.15,
        "degrees": 5.0,
        "scale": 0.6,
    },
    {
        "id": "s4_custom_baseline",
        "stage": "4_custom_baseline",
        "title": "Собственная модель: базовая конфигурация",
        "model": "models/custom_helmet_yolo.yaml",
        "pretrained": False,
        "epochs": 6,
        "imgsz": 640,
        "batch": 16,
        "optimizer": "SGD",
        "patience": 30,
        "mosaic": 1.0,
        "mixup": 0.0,
    },
    {
        "id": "s4_custom_improved",
        "stage": "4_custom_improved",
        "title": "Собственная модель: улучшенная конфигурация",
        "model": "models/custom_helmet_yolo.yaml",
        "pretrained": "yolo11n.pt",
        "epochs": 8,
        "imgsz": 640,
        "batch": 16,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "cos_lr": True,
        "patience": 40,
        "mosaic": 1.0,
        "mixup": 0.15,
        "degrees": 5.0,
        "scale": 0.6,
    },
]


def parse_args() -> argparse.Namespace:
    """Разбор параметров запуска экспериментов."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/helmet_yolo/data.yaml", help="Путь к data.yaml")
    parser.add_argument("--project", default="runs/detect", help="Каталог сохранения результатов")
    parser.add_argument("--device", default="cpu", help="Устройство обучения, например cpu или 0")
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел")
    parser.add_argument(
        "--profile",
        choices=["full", "fast"],
        default="full",
        help="Профиль запуска: полный или быстрый",
    )
    parser.add_argument(
        "--only",
        default="",
        help=(
            "Запуск только части экспериментов. "
            "Формат: идентификаторы через запятую, например s2_baseline_yolo11n,s3_improved_combo"
        ),
    )
    parser.add_argument(
        "--output",
        default="reports/metrics.json",
        help="Путь к JSON со структурированными результатами",
    )
    return parser.parse_args()


def apply_fast_profile(experiments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Сокращение параметров экспериментов для быстрой проверки пайплайна."""
    adjusted = copy.deepcopy(experiments)
    for experiment in adjusted:
        experiment["imgsz"] = 416
        experiment["batch"] = 8

        if experiment["stage"] in {"2_baseline", "3_hypothesis"}:
            experiment["epochs"] = 1
        elif experiment["stage"] in {"3_improved", "4_custom_baseline"}:
            experiment["epochs"] = 2
        elif experiment["stage"] == "4_custom_improved":
            experiment["epochs"] = 3

    return adjusted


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


def resolve_experiments(profile: str, only: str) -> list[dict[str, Any]]:
    """Выбор и фильтрация списка экспериментов под профиль запуска."""
    experiments = copy.deepcopy(EXPERIMENTS)
    if profile == "fast":
        experiments = apply_fast_profile(experiments)

    if not only:
        return experiments

    wanted_ids = [item.strip() for item in only.split(",") if item.strip()]
    if not wanted_ids:
        raise ValueError("Аргумент --only передан в пустом формате")

    known_ids = {item["id"] for item in experiments}
    unknown = [item for item in wanted_ids if item not in known_ids]
    if unknown:
        raise ValueError(f"Неизвестные идентификаторы экспериментов: {', '.join(unknown)}")

    selected = [item for item in experiments if item["id"] in wanted_ids]
    return selected


def train_and_validate(
    experiment: dict[str, Any],
    data: str,
    project: str,
    device: str,
    seed: int,
) -> dict[str, Any]:
    """Выполнение одного эксперимента: обучение и валидация лучшего веса."""
    experiment_id = experiment["id"]
    model_ref = experiment["model"]
    model = YOLO(model_ref)

    resolved_project = str(Path(project).resolve())
    train_args: dict[str, Any] = {
        "data": data,
        "epochs": experiment["epochs"],
        "imgsz": experiment["imgsz"],
        "batch": experiment["batch"],
        "project": resolved_project,
        "name": experiment_id,
        "device": device,
        "seed": seed,
        "workers": 0,
        "patience": experiment.get("patience", 20),
        "optimizer": experiment.get("optimizer", "auto"),
        "cos_lr": experiment.get("cos_lr", False),
        "mosaic": experiment.get("mosaic", 1.0),
        "mixup": experiment.get("mixup", 0.0),
        "degrees": experiment.get("degrees", 0.0),
        "scale": experiment.get("scale", 0.5),
    }

    for optional_key in ("lr0", "lrf"):
        if optional_key in experiment:
            train_args[optional_key] = experiment[optional_key]

    if "pretrained" in experiment:
        train_args["pretrained"] = experiment["pretrained"]

    started = time.perf_counter()
    model.train(**train_args)
    train_seconds = round(time.perf_counter() - started, 2)

    project_dir = Path(resolved_project)
    candidates = sorted(
        project_dir.glob(f"{experiment_id}*/weights/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"Лучший вес не найден для эксперимента '{experiment_id}'")
    best_weights = candidates[0]

    val_metrics = YOLO(str(best_weights)).val(
        data=data,
        imgsz=experiment["imgsz"],
        batch=experiment["batch"],
        device=device,
        project=resolved_project,
        name=f"{experiment_id}_val",
    )

    return {
        "id": experiment_id,
        "stage": experiment["stage"],
        "title": experiment["title"],
        "hypothesis": experiment.get("hypothesis", ""),
        "model": model_ref,
        "pretrained": experiment.get("pretrained", True),
        "epochs": experiment["epochs"],
        "imgsz": experiment["imgsz"],
        "batch": experiment["batch"],
        "optimizer": experiment.get("optimizer", "auto"),
        "weights": str(best_weights.resolve()),
        "train_seconds": train_seconds,
        "metrics": extract_metrics(val_metrics),
    }


def save_results(
    results: list[dict[str, Any]],
    output_path: Path,
    args: argparse.Namespace,
) -> None:
    """Сохранение результатов экспериментов в JSON."""
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "profile": args.profile,
        "device": args.device,
        "seed": args.seed,
        "data": str(Path(args.data).resolve()),
        "project": str(Path(args.project).resolve()),
        "runs": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    """Точка входа запуска полного цикла экспериментов."""
    args = parse_args()
    experiments = resolve_experiments(profile=args.profile, only=args.only)

    results: list[dict[str, Any]] = []
    for experiment in experiments:
        print(f"\n=== Запуск эксперимента: {experiment['id']} ===")
        result = train_and_validate(
            experiment=experiment,
            data=args.data,
            project=args.project,
            device=args.device,
            seed=args.seed,
        )
        results.append(result)
        print(
            "Завершено: "
            f"mAP50-95={result['metrics']['mAP50-95']:.4f}, "
            f"время={result['train_seconds']:.2f} с"
        )

    save_results(results=results, output_path=Path(args.output), args=args)
    print(f"\nРезультаты сохранены в {args.output}")


if __name__ == "__main__":
    main()
