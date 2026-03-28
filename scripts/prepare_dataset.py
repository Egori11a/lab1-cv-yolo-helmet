"""Подготовка датасета в формате YOLO из VOC-аннотаций Safety Helmet."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Разбор параметров подготовки датасета."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        default="",
        help="Путь к каталогу с подпапками Images и Annotations",
    )
    parser.add_argument(
        "--source-meta",
        default="data/source_path.json",
        help="Путь к JSON, сформированному скриптом download_dataset.py",
    )
    parser.add_argument(
        "--output-dir",
        default="data/helmet_yolo",
        help="Каталог для готового YOLO-датасета",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=240,
        help="Размер подвыборки изображений, 0 означает использование всего датасета",
    )
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Доля обучающей выборки")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Доля валидационной выборки")
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел")
    return parser.parse_args()


def resolve_raw_dir(raw_dir: str, source_meta: str) -> Path:
    """Определение каталога исходного датасета из аргумента или файла метаданных."""
    if raw_dir:
        path = Path(raw_dir).resolve()
    else:
        meta_path = Path(source_meta)
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Файл метаданных не найден: {meta_path}. Требуется запуск download_dataset.py"
            )
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        path = Path(data["dataset_dir"]).resolve()

    images_dir = path / "Images"
    annotations_dir = path / "Annotations"
    if not images_dir.exists() or not annotations_dir.exists():
        raise FileNotFoundError(
            f"В каталоге {path} отсутствуют подпапки Images/Annotations"
        )
    return path


def parse_annotation(xml_path: Path) -> tuple[int, int, list[tuple[str, int, int, int, int]]]:
    """Чтение VOC-аннотации: размеры изображения и список объектов."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    if size is None:
        raise ValueError(f"В файле {xml_path} отсутствует блок size")

    width = int(size.findtext("width", default="0"))
    height = int(size.findtext("height", default="0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Некорректный размер изображения в {xml_path}")

    objects: list[tuple[str, int, int, int, int]] = []
    for obj in root.findall("object"):
        class_name = obj.findtext("name", default="").strip()
        bndbox = obj.find("bndbox")
        if not class_name or bndbox is None:
            continue

        xmin = int(float(bndbox.findtext("xmin", default="0")))
        ymin = int(float(bndbox.findtext("ymin", default="0")))
        xmax = int(float(bndbox.findtext("xmax", default="0")))
        ymax = int(float(bndbox.findtext("ymax", default="0")))

        if xmax <= xmin or ymax <= ymin:
            continue
        objects.append((class_name, xmin, ymin, xmax, ymax))

    return width, height, objects


def to_yolo_line(
    class_id: int,
    xmin: int,
    ymin: int,
    xmax: int,
    ymax: int,
    width: int,
    height: int,
) -> str:
    """Преобразование прямоугольника из VOC в строку формата YOLO."""
    x_center = ((xmin + xmax) / 2.0) / width
    y_center = ((ymin + ymax) / 2.0) / height
    box_width = (xmax - xmin) / width
    box_height = (ymax - ymin) / height
    return f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"


def split_items(items: list[Path], train_ratio: float, val_ratio: float) -> dict[str, list[Path]]:
    """Разделение списка файлов на train/val/test."""
    total = len(items)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return {
        "train": items[:train_end],
        "val": items[train_end:val_end],
        "test": items[val_end:],
    }


def build_dataset(args: argparse.Namespace) -> dict[str, object]:
    """Подготовка структуры YOLO-датасета и сохранение файлов разметки."""
    raw_root = resolve_raw_dir(args.raw_dir, args.source_meta)
    images_src = raw_root / "Images"
    ann_src = raw_root / "Annotations"

    image_files = sorted(images_src.glob("*.png")) + sorted(images_src.glob("*.jpg"))
    pairs = [img for img in image_files if (ann_src / f"{img.stem}.xml").exists()]
    if not pairs:
        raise RuntimeError("Не найдено ни одной пары изображение + xml-аннотация")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)

    if args.sample_size > 0 and args.sample_size < len(pairs):
        pairs = pairs[: args.sample_size]

    class_names: set[str] = set()
    for image_path in pairs:
        xml_path = ann_src / f"{image_path.stem}.xml"
        _, _, objects = parse_annotation(xml_path)
        for class_name, *_ in objects:
            class_names.add(class_name)

    sorted_classes = sorted(class_names)
    if not sorted_classes:
        raise RuntimeError("Классы не обнаружены в выбранной выборке")

    class_to_id = {name: idx for idx, name in enumerate(sorted_classes)}
    splits = split_items(pairs, args.train_ratio, args.val_ratio)

    output_dir = Path(args.output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for split_name in ("train", "val", "test"):
        (output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    skipped_images = 0
    for split_name, split_items_list in splits.items():
        for image_path in split_items_list:
            xml_path = ann_src / f"{image_path.stem}.xml"
            width, height, objects = parse_annotation(xml_path)

            yolo_lines: list[str] = []
            for class_name, xmin, ymin, xmax, ymax in objects:
                class_id = class_to_id[class_name]
                yolo_lines.append(
                    to_yolo_line(class_id, xmin, ymin, xmax, ymax, width, height)
                )

            if not yolo_lines:
                skipped_images += 1
                continue

            target_image = output_dir / "images" / split_name / image_path.name
            target_label = output_dir / "labels" / split_name / f"{image_path.stem}.txt"
            shutil.copy2(image_path, target_image)
            target_label.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

    yaml_content = (
        f"path: {output_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"names: {sorted_classes}\n"
    )
    (output_dir / "data.yaml").write_text(yaml_content, encoding="utf-8")

    summary = {
        "raw_root": str(raw_root),
        "output_dir": str(output_dir.resolve()),
        "selected_images": len(pairs),
        "skipped_without_boxes": skipped_images,
        "classes": sorted_classes,
        "split_counts": {
            split_name: len(list((output_dir / "images" / split_name).glob("*")))
            for split_name in ("train", "val", "test")
        },
        "sample_size": args.sample_size,
        "seed": args.seed,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    """Точка входа подготовки YOLO-датасета."""
    args = parse_args()
    ratio_sum = args.train_ratio + args.val_ratio
    if ratio_sum >= 1.0:
        raise ValueError("Сумма train_ratio и val_ratio должна быть меньше 1.0")

    summary = build_dataset(args)
    print("Подготовка датасета завершена")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
