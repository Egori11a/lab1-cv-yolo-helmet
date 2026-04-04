# Отчёты

Каталог содержит отчёт лабораторной работы и выгрузку метрик по этапам 2-4.

Команды формирования отчёта:

```bash
python scripts/run_experiments.py --profile fast --device cpu
python scripts/build_report.py
```

Ожидаемые файлы:
- `metrics.json` — результаты запусков по этапам `2_baseline`, `3_hypothesis`, `3_improved`, `4_custom_baseline`, `4_custom_improved`.
- `cv_report.md` — сводный отчёт с таблицами, сравнениями и выводами.
