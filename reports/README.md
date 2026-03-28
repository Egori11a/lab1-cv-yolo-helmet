# Отчёты

Каталог содержит отчёт лабораторной работы и выгрузку метрик после выполнения скриптов обучения.

Команды формирования отчёта:

```bash
python scripts/run_experiments.py --device cpu
python scripts/build_report.py
```

Ожидаемые файлы:
- `metrics.json` — метрики baseline/improved.
- `cv_report.md` — сводный отчёт по этапам лабораторной работы.
