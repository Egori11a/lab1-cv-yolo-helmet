# Лабораторная работа 1 (CV, оценка 3)

Репозиторий содержит исследование моделей обнаружения и распознавания объектов на базе семейства YOLOv11 (Ultralytics).
Скрипты выполняются из корня репозитория `lab1-cv-yolo-helmet`.

## Содержимое
- `scripts/download_dataset.py` — загрузка датасета из Kaggle и сохранение метаданных источника.
- `scripts/prepare_dataset.py` — подготовка подвыборки, конвертация VOC -> YOLO, создание `data.yaml`.
- `scripts/run_experiments.py` — выполнение пунктов 2-4: бейзлайн, гипотезы, улучшенный бейзлайн, собственная модель.
- `models/custom_helmet_yolo.yaml` — собственная архитектура детектора для пункта 4.
- `scripts/build_report.py` — генерация отчёта по результатам.
- `scripts/infer.py` — инференс лучшей модели и сохранение изображений с детекциями.

## Используемый набор данных
- Источник: Safety Helmet Wearing Dataset (Kaggle).
- Практическая задача: автоматический контроль ношения касок на производственной площадке.

## Требования к окружению
- Python 3.10+.
- Доступ к Kaggle API.
- Для Kaggle API используется один из вариантов:
  - переменные окружения `KAGGLE_USERNAME` и `KAGGLE_KEY`;
  - файл `%USERPROFILE%\.kaggle\kaggle.json`.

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

## Выполнение исследования (пункты 2-4)
Полный режим:
```bash
python scripts/run_experiments.py --profile full --device cpu
python scripts/build_report.py
```

Проверочный режим:
```bash
python scripts/run_experiments.py --profile fast --device cpu
python scripts/build_report.py
```

Запуск части экспериментов:
```bash
python scripts/run_experiments.py --profile fast --device cpu --only s2_baseline_yolo11n,s3_improved_combo
```

## Артефакты после запуска
- `reports/metrics.json` — структурированные результаты всех запусков.
- `reports/cv_report.md` — итоговый отчёт с таблицами и сравнениями по пунктам 2-4.
- `runs/detect/...` — веса, кривые обучения, confusion matrix и прочие артефакты Ultralytics.

## Инференс
```bash
python scripts/infer.py --weights runs/detect/s3_improved_combo/weights/best.pt --device cpu
```

Результаты инференса сохраняются в `runs/predict/helmet_demo`.
