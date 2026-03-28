# Лабораторная работа 1 (CV, оценка 3)

Репозиторий содержит исследование моделей обнаружения и распознавания объектов на базе семейства YOLOv11 (Ultralytics).
Скрипты выполняются из корня репозитория `lab1-cv-yolo`.

## Содержимое
- `scripts/download_dataset.py` — загрузка датасета из Kaggle и сохранение метаданных источника.
- `scripts/prepare_dataset.py` — подготовка подвыборки, конвертация VOC → YOLO, создание `data.yaml`.
- `scripts/run_experiments.py` — обучение и валидация baseline/improved конфигураций.
- `scripts/build_report.py` — генерация отчёта по результатам.
- `scripts/infer.py` — инференс модели и сохранение изображений с детекциями.

## Используемый набор данных
- Источник: Safety Helmet Wearing Dataset (Kaggle).
- Задача: автоматический контроль наличия каски на производственной площадке.

## Требования к окружению
- Python 3.10+.
- Доступ к Kaggle API.
- Для Kaggle API используется один из вариантов:
  - переменные окружения `KAGGLE_USERNAME` и `KAGGLE_KEY`;
  - файл `%USERPROFILE%\\.kaggle\\kaggle.json`.

## Установка зависимостей
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Подготовка данных
```bash
python scripts/download_dataset.py
python scripts/prepare_dataset.py --sample-size 240 --seed 42
```

Результаты подготовки:
- `data/helmet_yolo/data.yaml`
- `data/helmet_yolo/summary.json`

## Обучение и оценка
Полный режим:
```bash
python scripts/run_experiments.py --device cpu
python scripts/build_report.py
```

Проверочный режим:
```bash
python scripts/run_experiments.py --fast --device cpu
python scripts/build_report.py
```

Формируемые артефакты:
- `reports/metrics.json`
- `reports/cv_report.md`
- `runs/detect/...`

## Инференс
```bash
python scripts/infer.py --weights runs/detect/improved/weights/best.pt --device cpu
```

Результаты инференса сохраняются в `runs/predict/helmet_demo`.
