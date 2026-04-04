"""Формирование итогового markdown-отчёта по пунктам 2-4 лабораторной работы."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

STAGE_ORDER = [
    "2_baseline",
    "3_hypothesis",
    "3_improved",
    "4_custom_baseline",
    "4_custom_improved",
]


def parse_args() -> argparse.Namespace:
    """Разбор параметров генерации отчёта."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        default="reports/metrics.json",
        help="Путь к JSON с результатами экспериментов",
    )
    parser.add_argument(
        "--dataset-summary",
        default="data/helmet_yolo/summary.json",
        help="Путь к JSON со сводкой подготовленного датасета",
    )
    parser.add_argument(
        "--output",
        default="reports/cv_report.md",
        help="Путь к markdown-отчёту",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    """Чтение JSON-файла с проверкой существования."""
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def metric_value(item: dict[str, Any], key: str) -> float:
    """Безопасное получение значения метрики."""
    metrics = item.get("metrics", {})
    try:
        return float(metrics.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def format_row(item: dict[str, Any]) -> str:
    """Формирование строки таблицы по одному запуску."""
    return (
        "| {id} | {model} | {epochs} | {optimizer} | {time:.2f} | {p:.4f} | {r:.4f} | {m50:.4f} | {m95:.4f} |"
    ).format(
        id=item.get("id", "-"),
        model=item.get("model", "-"),
        epochs=item.get("epochs", "-"),
        optimizer=item.get("optimizer", "-"),
        time=float(item.get("train_seconds", 0.0)),
        p=metric_value(item, "precision"),
        r=metric_value(item, "recall"),
        m50=metric_value(item, "mAP50"),
        m95=metric_value(item, "mAP50-95"),
    )


def best_by_map95(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Выбор лучшего запуска по mAP50-95."""
    if not items:
        return None
    return max(items, key=lambda item: metric_value(item, "mAP50-95"))


def percent_delta(new_value: float, old_value: float) -> float:
    """Расчёт относительного изменения в процентах."""
    if abs(old_value) < 1e-12:
        return 0.0
    return (new_value - old_value) / old_value * 100.0


def build_report(metrics_payload: dict[str, Any], dataset_summary: dict[str, Any]) -> str:
    """Сборка итогового отчёта по этапам 2, 3 и 4."""
    runs = metrics_payload.get("runs", [])
    runs_by_stage: dict[str, list[dict[str, Any]]] = {stage: [] for stage in STAGE_ORDER}
    for item in runs:
        stage = item.get("stage")
        if stage in runs_by_stage:
            runs_by_stage[stage].append(item)

    stage2 = runs_by_stage["2_baseline"]
    stage3_hyp = runs_by_stage["3_hypothesis"]
    stage3_improved = runs_by_stage["3_improved"]
    stage4_base = runs_by_stage["4_custom_baseline"]
    stage4_improved = runs_by_stage["4_custom_improved"]

    best_stage2 = best_by_map95(stage2)
    best_stage3_improved = best_by_map95(stage3_improved)
    best_stage4_base = best_by_map95(stage4_base)
    best_stage4_improved = best_by_map95(stage4_improved)

    classes = dataset_summary.get("classes", [])
    split_counts = dataset_summary.get("split_counts", {})

    lines: list[str] = [
        "# Лабораторная работа 1 (оценка 3)",
        "",
        "## 1. Выбор начальных условий",
        "### 1.1 Набор данных",
        "- Набор данных: Safety Helmet Wearing Dataset (Kaggle).",
        "- Практическая задача: автоматический контроль ношения касок на строительных и производственных площадках.",
        "- Обоснование: решение снижает риски нарушений охраны труда и ускоряет контроль техники безопасности.",
        f"- Количество изображений в исследовании: {dataset_summary.get('selected_images', 0)}.",
        f"- Классы объектов: {', '.join(classes) if classes else 'не определены'}.",
        (
            "- Разделение выборки: "
            f"train = {split_counts.get('train', 0)}, "
            f"val = {split_counts.get('val', 0)}, "
            f"test = {split_counts.get('test', 0)}."
        ),
        "",
        "### 1.2 Метрики качества",
        "- Precision: доля корректных обнаружений среди всех предсказаний модели.",
        "- Recall: доля найденных объектов среди всех размеченных объектов.",
        "- mAP@0.5: интегральная метрика качества обнаружения при IoU=0.5.",
        "- mAP@0.5:0.95: более строгая интегральная метрика локализации (основная для сравнения).",
        "",
        "## 2. Создание бейзлайна и оценка качества",
        "| Эксперимент | Модель | Эпохи | Optimizer | Время, c | Precision | Recall | mAP50 | mAP50-95 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]

    if stage2:
        for item in stage2:
            lines.append(format_row(item))
    else:
        lines.append("| Нет данных | - | - | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "## 3. Улучшение бейзлайна",
            "### 3.1 Проверка гипотез",
            "| Эксперимент | Модель | Эпохи | Optimizer | Время, c | Precision | Recall | mAP50 | mAP50-95 |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )

    if stage3_hyp:
        for item in stage3_hyp:
            lines.append(format_row(item))
        lines.extend(["", "Гипотезы и формулировки:"])
        for item in stage3_hyp:
            hypothesis = item.get("hypothesis", "Формулировка не указана.")
            lines.append(f"- `{item.get('id', '-')}`: {hypothesis}")
    else:
        lines.append("| Нет данных | - | - | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "### 3.2 Улучшенный бейзлайн",
            "| Эксперимент | Модель | Эпохи | Optimizer | Время, c | Precision | Recall | mAP50 | mAP50-95 |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )

    if stage3_improved:
        for item in stage3_improved:
            lines.append(format_row(item))
    else:
        lines.append("| Нет данных | - | - | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "## 4. Имплементация алгоритма машинного обучения",
            "### 4.1 Собственная модель (базовая)",
            "| Эксперимент | Модель | Эпохи | Optimizer | Время, c | Precision | Recall | mAP50 | mAP50-95 |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )

    if stage4_base:
        for item in stage4_base:
            lines.append(format_row(item))
    else:
        lines.append("| Нет данных | - | - | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "### 4.2 Собственная модель с техниками улучшенного бейзлайна",
            "| Эксперимент | Модель | Эпохи | Optimizer | Время, c | Precision | Recall | mAP50 | mAP50-95 |",
            "|---|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )

    if stage4_improved:
        for item in stage4_improved:
            lines.append(format_row(item))
    else:
        lines.append("| Нет данных | - | - | - | - | - | - | - | - |")

    lines.extend(["", "## Сравнение результатов"])

    if best_stage2 and best_stage3_improved:
        stage2_map95 = metric_value(best_stage2, "mAP50-95")
        stage3_map95 = metric_value(best_stage3_improved, "mAP50-95")
        delta = percent_delta(stage3_map95, stage2_map95)
        lines.append(
            "- Улучшенный бейзлайн vs лучший бейзлайн из пункта 2: "
            f"{stage2_map95:.4f} -> {stage3_map95:.4f} "
            f"(изменение {delta:+.2f}%)."
        )

    if best_stage4_base and best_stage2:
        stage2_map95 = metric_value(best_stage2, "mAP50-95")
        custom_base_map95 = metric_value(best_stage4_base, "mAP50-95")
        delta = percent_delta(custom_base_map95, stage2_map95)
        lines.append(
            "- Собственная модель (базовая) vs лучший бейзлайн пункта 2: "
            f"{stage2_map95:.4f} -> {custom_base_map95:.4f} "
            f"(изменение {delta:+.2f}%)."
        )

    if best_stage4_improved and best_stage3_improved:
        stage3_map95 = metric_value(best_stage3_improved, "mAP50-95")
        custom_improved_map95 = metric_value(best_stage4_improved, "mAP50-95")
        delta = percent_delta(custom_improved_map95, stage3_map95)
        lines.append(
            "- Собственная модель (улучшенная) vs улучшенный бейзлайн пункта 3: "
            f"{stage3_map95:.4f} -> {custom_improved_map95:.4f} "
            f"(изменение {delta:+.2f}%)."
        )

    lines.extend(
        [
            "",
            "## Выводы",
            "- Пункты 2-4 выполнены единым воспроизводимым пайплайном на Ultralytics YOLOv11.",
            "- Для итогового выбора конфигурации использована метрика mAP50-95 как наиболее строгая метрика локализации.",
            "- Собственная архитектура детектора обучена отдельно в базовой и улучшенной конфигурациях, что закрывает пункт 4 задания.",
        ]
    )

    return "\n".join(lines) + "\n"


def main() -> None:
    """Точка входа генерации отчёта."""
    args = parse_args()
    metrics_payload = load_json(Path(args.metrics))
    dataset_summary = load_json(Path(args.dataset_summary))

    report = build_report(metrics_payload=metrics_payload, dataset_summary=dataset_summary)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")

    print(f"Отчёт сформирован: {output_path}")


if __name__ == "__main__":
    main()
