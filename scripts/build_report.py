"""Формирование markdown-отчёта по результатам экспериментов YOLOv11."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Разбор параметров генерации отчёта."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="reports/metrics.json", help="Путь к JSON с метриками")
    parser.add_argument(
        "--dataset-summary",
        default="data/helmet_yolo/summary.json",
        help="Путь к JSON со сводкой подготовленного датасета",
    )
    parser.add_argument("--output", default="reports/cv_report.md", help="Путь к markdown-отчёту")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    """Чтение JSON-файла с проверкой существования."""
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def format_metric_row(item: dict[str, Any]) -> str:
    """Формирование строки таблицы метрик в markdown."""
    metrics = item.get("metrics", {})
    return "| {exp} | {model} | {epochs} | {time:.2f} | {p:.4f} | {r:.4f} | {m50:.4f} | {m95:.4f} |".format(
        exp=item.get("experiment", "-"),
        model=item.get("model", "-"),
        epochs=item.get("epochs", "-"),
        time=float(item.get("train_seconds", 0.0)),
        p=float(metrics.get("precision", 0.0)),
        r=float(metrics.get("recall", 0.0)),
        m50=float(metrics.get("mAP50", 0.0)),
        m95=float(metrics.get("mAP50-95", 0.0)),
    )


def build_report(metrics: list[dict[str, Any]], dataset_summary: dict[str, Any]) -> str:
    """Сборка итогового текста отчёта по требованиям лабораторной работы."""
    classes = dataset_summary.get("classes", [])
    split_counts = dataset_summary.get("split_counts", {})

    lines = [
        "# Лабораторная работа 1 (оценка 3)",
        "",
        "## 1. Выбор начальных условий",
        "### 1.1 Набор данных",
        "- Набор данных: Safety Helmet Wearing Dataset (Kaggle).",
        "- Практическая задача: автоматический контроль наличия каски на производственной площадке.",
        "- Причина выбора: задача напрямую связана с охраной труда и снижением риска травм.",
        f"- Количество выбранных изображений: {dataset_summary.get('selected_images', 0)}.",
        f"- Классы объектов: {', '.join(classes) if classes else 'не определены'}.",
        "- Разделение выборки:",
        f"  train = {split_counts.get('train', 0)}, val = {split_counts.get('val', 0)}, test = {split_counts.get('test', 0)}.",
        "",
        "### 1.2 Метрики качества",
        "- Precision: доля корректных обнаружений среди всех предсказаний модели.",
        "- Recall: доля найденных объектов среди всех объектов разметки.",
        "- mAP@0.5: агрегированная точность детекции при IoU=0.5.",
        "- mAP@0.5:0.95: более строгая интегральная оценка качества локализации.",
        "",
        "## 2. Создание бейзлайна и оценка качества",
        "| Эксперимент | Модель | Эпохи | Время обучения, c | Precision | Recall | mAP50 | mAP50-95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for item in metrics:
        lines.append(format_metric_row(item))

    lines.extend(
        [
            "",
            "## 3. Улучшение бейзлайна",
            "- Гипотеза: переход к более ёмкой модели (yolo11s) и усиление аугментаций улучшит качество детекции мелких объектов.",
            "- Проверка гипотезы: сравнение baseline и improved по mAP50-95 и сопутствующим метрикам.",
            "- Улучшенный бейзлайн: AdamW, cosine LR, mixup и yolo11s.",
            "",
            "## 4. Выводы",
            "- Итоговое решение определяется сравнением строк baseline/improved по mAP50-95 как основной метрике качества локализации.",
            "- При равном качестве предпочтение определяется по времени обучения и стабильности метрик precision/recall.",
        ]
    )

    return "\n".join(lines) + "\n"


def main() -> None:
    """Точка входа генерации отчёта."""
    args = parse_args()
    metrics = load_json(Path(args.metrics))
    dataset_summary = load_json(Path(args.dataset_summary))

    report = build_report(metrics=metrics, dataset_summary=dataset_summary)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print(f"Отчёт сформирован: {output_path}")


if __name__ == "__main__":
    main()
